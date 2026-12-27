cmake_minimum_required(VERSION 3.19)

include(cmake/Versions.cmake)

project(mj_kdl_wrapper VERSION ${MJ_KDL_VERSION} LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

# The installed bundled models are cached here.
if(DEFINED ENV{XDG_CACHE_HOME} AND NOT "$ENV{XDG_CACHE_HOME}" STREQUAL "")
    set(_MJ_KDL_CACHE_ROOT "$ENV{XDG_CACHE_HOME}/mj_kdl_wrapper")
elseif(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
    set(_MJ_KDL_CACHE_ROOT "$ENV{HOME}/.cache/mj_kdl_wrapper")
endif()

# The checkout `vcs import < mj_kdl_wrapper.repos` places here. Render and the viewer compile its
# C++ renderer and Studio sources, which the release archive leaves out; the core needs none.
set(
  MJ_KDL_MUJOCO_DIR "${CMAKE_SOURCE_DIR}/third_party/mujoco"
  CACHE PATH
  "MuJoCo source checkout"
)

# Only the secorolab fork is used; a system liborocos-kdl never is.
set(
  MJ_KDL_OROCOS_KDL_DIR "${CMAKE_SOURCE_DIR}/third_party/orocos_kinematics_dynamics"
  CACHE PATH
  "Orocos KDL fork source checkout"
)
# For colcon: one shared liborocos-kdl and PyKDL per process, never two copies with the same
# SONAME. The prefix must hold the secorolab fork; overrides MJ_KDL_OROCOS_KDL_DIR.
set(
  MJ_KDL_OROCOS_KDL_INSTALL_DIR ""
  CACHE PATH
  "Pre-installed Orocos KDL prefix to consume (skips building/bundling the fork)"
)
# The found package must be the secorolab fork, not a stock distro KDL. Overrides
# MJ_KDL_OROCOS_KDL_INSTALL_DIR and the in-tree build.
option(
  MJ_KDL_OROCOS_KDL_FROM_PACKAGE
  "Consume Orocos KDL via find_package(orocos_kdl) instead of building the fork"
  OFF
)

# AUTO builds a component when the system libraries it needs are found (render needs none); the
# viewer needs render.
set(MJ_KDL_WITH_RENDER "AUTO" CACHE STRING "Build the render target: AUTO, ON, or OFF")
set_property(CACHE MJ_KDL_WITH_RENDER PROPERTY STRINGS AUTO ON OFF)
set(MJ_KDL_WITH_VIEWER "AUTO" CACHE STRING "Build the viewer target: AUTO, ON, or OFF")
set_property(CACHE MJ_KDL_WITH_VIEWER PROPERTY STRINGS AUTO ON OFF)

set(MJ_KDL_RENDER_ENABLED ON)
if(MJ_KDL_WITH_RENDER STREQUAL "OFF")
    set(MJ_KDL_RENDER_ENABLED OFF)
endif()

set(MJ_KDL_VIEWER_ENABLED OFF)
if(NOT MJ_KDL_WITH_VIEWER STREQUAL "OFF")
    if(MJ_KDL_WITH_VIEWER STREQUAL "ON" AND NOT MJ_KDL_RENDER_ENABLED)
        message(FATAL_ERROR "MJ_KDL_WITH_VIEWER=ON needs the render target (MJ_KDL_WITH_RENDER)")
    endif()
    # SDL2, linked statically, opens its window through X11.
    if(MJ_KDL_WITH_VIEWER STREQUAL "AUTO")
        find_package(X11 QUIET)
    else()
        find_package(X11 REQUIRED)
    endif()
    if(X11_FOUND AND MJ_KDL_RENDER_ENABLED)
        set(MJ_KDL_VIEWER_ENABLED ON)
    endif()
endif()
message(STATUS "render : ${MJ_KDL_RENDER_ENABLED} (MJ_KDL_WITH_RENDER=${MJ_KDL_WITH_RENDER})")
message(STATUS "viewer : ${MJ_KDL_VIEWER_ENABLED} (MJ_KDL_WITH_VIEWER=${MJ_KDL_WITH_VIEWER})")

include(FetchContent)
# SDL2 and webp take their options from plain variables.
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

# MuJoCo's release archive: libmujoco, the Filament renderer, headers, plugins and assets.
# FETCHCONTENT_SOURCE_DIR_MUJOCO_RELEASE names an unpacked one to use instead of the download.
# A wheel links it too and loads the same libraries from the mujoco package ($ORIGIN/../mujoco).
if(NOT DEFINED MJ_KDL_MUJOCO_SHA256_${CMAKE_SYSTEM_PROCESSOR})
    message(FATAL_ERROR "MuJoCo publishes no Linux release for ${CMAKE_SYSTEM_PROCESSOR}")
endif()
set(_mj_kdl_mujoco_url "https://github.com/google-deepmind/mujoco/releases/download")
string(APPEND _mj_kdl_mujoco_url "/${MJ_KDL_MUJOCO_VERSION}/mujoco-${MJ_KDL_MUJOCO_VERSION}")
string(APPEND _mj_kdl_mujoco_url "-linux-${CMAKE_SYSTEM_PROCESSOR}.tar.gz")
FetchContent_Declare(mujoco_release
  URL      "${_mj_kdl_mujoco_url}"
  URL_HASH "SHA256=${MJ_KDL_MUJOCO_SHA256_${CMAKE_SYSTEM_PROCESSOR}}"
)
FetchContent_MakeAvailable(mujoco_release)

set(MUJOCO_LIB_DIR "${mujoco_release_SOURCE_DIR}/lib")
set(MJ_KDL_MUJOCO_PLUGIN_DIR "${mujoco_release_SOURCE_DIR}/bin/mujoco_plugin")
set(_MJ_KDL_MUJOCO_LIB "${MUJOCO_LIB_DIR}/libmujoco.so.${MJ_KDL_MUJOCO_VERSION}")
if(NOT EXISTS "${_MJ_KDL_MUJOCO_LIB}")
    message(FATAL_ERROR "No MuJoCo ${MJ_KDL_MUJOCO_VERSION} at ${mujoco_release_SOURCE_DIR}")
endif()
add_library(mujoco::mujoco SHARED IMPORTED GLOBAL)
set_target_properties(mujoco::mujoco PROPERTIES
  IMPORTED_LOCATION "${_MJ_KDL_MUJOCO_LIB}"
  IMPORTED_SONAME "libmujoco.so.${MJ_KDL_MUJOCO_VERSION}"
  INTERFACE_INCLUDE_DIRECTORIES "${mujoco_release_SOURCE_DIR}/include"
)
message(STATUS "MuJoCo : ${mujoco_release_SOURCE_DIR}")

if(MJ_KDL_RENDER_ENABLED)
    if(NOT EXISTS "${MJ_KDL_MUJOCO_DIR}/CMakeLists.txt")
        message(FATAL_ERROR
          "No MuJoCo source at ${MJ_KDL_MUJOCO_DIR}. Run 'vcs import < mj_kdl_wrapper.repos', "
          "point MJ_KDL_MUJOCO_DIR at a MuJoCo ${MJ_KDL_MUJOCO_VERSION} checkout, or build the "
          "core only with -DMJ_KDL_WITH_RENDER=OFF -DMJ_KDL_WITH_VIEWER=OFF.")
    endif()
    file(STRINGS "${MJ_KDL_MUJOCO_DIR}/include/mujoco/mujoco.h" MUJOCO_VERSION_HEADER_LINE
         REGEX "^#define mjVERSION_HEADER ")
    string(REGEX REPLACE ".*mjVERSION_HEADER +([0-9]+).*" "\\1" MUJOCO_VERSION_HEADER
           "${MUJOCO_VERSION_HEADER_LINE}")
    if(NOT MUJOCO_VERSION_HEADER STREQUAL "${MJ_KDL_MUJOCO_VERSION_HEADER}")
        message(FATAL_ERROR
          "mj_kdl_wrapper requires MuJoCo ${MJ_KDL_MUJOCO_VERSION} "
          "(mjVERSION_HEADER ${MJ_KDL_MUJOCO_VERSION_HEADER}), but found "
          "${MUJOCO_VERSION_HEADER} at ${MJ_KDL_MUJOCO_DIR}. "
          "Run 'vcs import < mj_kdl_wrapper.repos'.")
    endif()

    add_library(mujoco::filament SHARED IMPORTED GLOBAL)
    set_target_properties(mujoco::filament PROPERTIES
      IMPORTED_LOCATION "${MUJOCO_LIB_DIR}/libmujoco_filament.so"
      INTERFACE_LINK_LIBRARIES mujoco::mujoco
    )

    # libmujoco_filament and MuJoCo's Python modules hold classes of the same names as the static
    # libraries below, built with another C++ library; render and the viewer link with this to
    # keep theirs inside, or the loader could mix the two.
    set(_MJ_KDL_HIDE_STATIC "LINKER:--exclude-libs,ALL")

    file(GLOB _mj_kdl_renderer_sources "${MJ_KDL_MUJOCO_DIR}/src/render/filament/support/*.cc")
    list(FILTER _mj_kdl_renderer_sources EXCLUDE REGEX "/imgui_bridge\\.cc$")
    add_library(mj_kdl_mujoco_renderer STATIC ${_mj_kdl_renderer_sources})
    set_target_properties(mj_kdl_mujoco_renderer PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(mj_kdl_mujoco_renderer SYSTEM PUBLIC "${MJ_KDL_MUJOCO_DIR}/src")
    target_link_libraries(mj_kdl_mujoco_renderer PUBLIC mujoco::filament)
endif()

if(MJ_KDL_VIEWER_ENABLED)
    # At the commits MuJoCo pins: libmujoco_filament's ImGui draws in the viewer's context, so
    # the two must be the same version.
    foreach(_dep dear_imgui:ocornut/imgui implot:epezent/implot sdl2:libsdl-org/SDL
            libwebp:webmproject/libwebp)
        string(REPLACE ":" ";" _dep "${_dep}")
        list(GET _dep 0 _name)
        list(GET _dep 1 _repo)
        file(READ "${MJ_KDL_MUJOCO_DIR}/cmake/third_party_deps/${_name}.cmake" _pin)
        if(NOT _pin MATCHES "set\\(MUJOCO_DEP_VERSION_${_name}[ \n]+([^ \n]+)")
            message(FATAL_ERROR "No ${_name} version in MuJoCo ${MJ_KDL_MUJOCO_VERSION}")
        endif()
        # SOURCE_SUBDIR names nothing, so this only downloads; add_subdirectory() below adds the
        # ones with a CMake project, without their install rules.
        FetchContent_Declare(${_name}
          URL           "https://github.com/${_repo}/archive/${CMAKE_MATCH_1}.tar.gz"
          SOURCE_SUBDIR none
        )
        FetchContent_MakeAvailable(${_name})
    endforeach()

    function(mj_kdl_add_viewer_dependencies)
        set(CMAKE_POLICY_VERSION_MINIMUM 3.16)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON)
        set(BUILD_SHARED_LIBS OFF)
        set(SDL_SHARED OFF)
        set(SDL_STATIC ON)
        set(SDL_TEST OFF)
        set(SDL_AUDIO OFF)
        add_subdirectory("${sdl2_SOURCE_DIR}" "${sdl2_BINARY_DIR}" EXCLUDE_FROM_ALL)
        add_subdirectory("${libwebp_SOURCE_DIR}" "${libwebp_BINARY_DIR}" EXCLUDE_FROM_ALL)
    endfunction()
    mj_kdl_add_viewer_dependencies()

    set(_mj_kdl_studio_sources)
    foreach(_dir hal io render sim ux)
        file(GLOB _sources "${MJ_KDL_MUJOCO_DIR}/studio/${_dir}/*.cc")
        list(APPEND _mj_kdl_studio_sources ${_sources})
    endforeach()
    # Linux takes the zenity file dialog. A plugin registers itself from a static initialiser, which
    # the linker drops from a static library.
    list(FILTER _mj_kdl_studio_sources EXCLUDE
      REGEX "(_test|_win|/file_dialog|/object_launcher_plugin)\\.cc$")
    add_library(mj_kdl_mujoco_studio STATIC
      ${_mj_kdl_studio_sources}
      "${MJ_KDL_MUJOCO_DIR}/src/render/filament/support/imgui_bridge.cc"
      "${dear_imgui_SOURCE_DIR}/imgui.cpp"
      "${dear_imgui_SOURCE_DIR}/imgui_demo.cpp"
      "${dear_imgui_SOURCE_DIR}/imgui_draw.cpp"
      "${dear_imgui_SOURCE_DIR}/imgui_tables.cpp"
      "${dear_imgui_SOURCE_DIR}/imgui_widgets.cpp"
      "${dear_imgui_SOURCE_DIR}/backends/imgui_impl_sdl2.cpp"
      "${dear_imgui_SOURCE_DIR}/misc/cpp/imgui_stdlib.cpp"
      "${implot_SOURCE_DIR}/implot.cpp"
      "${implot_SOURCE_DIR}/implot_demo.cpp"
      "${implot_SOURCE_DIR}/implot_items.cpp"
    )
    set_target_properties(mj_kdl_mujoco_studio PROPERTIES POSITION_INDEPENDENT_CODE ON)
    # Before the release's own copies of the ImGui headers.
    target_include_directories(mj_kdl_mujoco_studio SYSTEM BEFORE PUBLIC
      "${MJ_KDL_MUJOCO_DIR}"
      "${dear_imgui_SOURCE_DIR}"
      "${implot_SOURCE_DIR}"
    )
    # webp writes Save Screenshot's file, as in Studio's own app.
    target_link_libraries(mj_kdl_mujoco_studio PUBLIC
      mj_kdl_mujoco_renderer SDL2::SDL2-static webp)
endif()

include(ExternalProject)
# KDL's public headers include <Eigen/Core>, whichever KDL is used.
find_package(Eigen3 REQUIRED NO_MODULE)
# TRUE only when the fork is built here; it gates building PyKDL and bundling and installing KDL.
set(_MJ_KDL_BUILD_OROCOS_KDL FALSE)
if(MJ_KDL_OROCOS_KDL_FROM_PACKAGE)
  find_package(orocos_kdl REQUIRED)
  set(orocos_kdl_LIBRARIES orocos-kdl)
  set(orocos_kdl_DIR "found: orocos_kdl package")
  message(STATUS "Orocos KDL: using found orocos_kdl package")
elseif(MJ_KDL_OROCOS_KDL_INSTALL_DIR)
  find_path(MJ_KDL_OROCOS_KDL_INCLUDE_DIR kdl/chain.hpp
            PATHS "${MJ_KDL_OROCOS_KDL_INSTALL_DIR}/include"
            NO_DEFAULT_PATH REQUIRED)
  find_library(MJ_KDL_OROCOS_KDL_LIBRARY orocos-kdl
               PATHS "${MJ_KDL_OROCOS_KDL_INSTALL_DIR}/lib"
               NO_DEFAULT_PATH REQUIRED)
  add_library(orocos-kdl SHARED IMPORTED GLOBAL)
  set_target_properties(orocos-kdl PROPERTIES
    IMPORTED_LOCATION "${MJ_KDL_OROCOS_KDL_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${MJ_KDL_OROCOS_KDL_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES Eigen3::Eigen
  )
  get_target_property(_mj_kdl_eigen_inc Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
  set(orocos_kdl_LIBRARIES    orocos-kdl)
  set(orocos_kdl_INCLUDE_DIRS "${MJ_KDL_OROCOS_KDL_INCLUDE_DIR}" ${_mj_kdl_eigen_inc})
  set(orocos_kdl_DIR          "installed: ${MJ_KDL_OROCOS_KDL_INSTALL_DIR}")
  message(STATUS "Orocos KDL: using installed prefix ${MJ_KDL_OROCOS_KDL_INSTALL_DIR}")
else()
set(_MJ_KDL_BUILD_OROCOS_KDL TRUE)
set(_MJ_KDL_OROCOS_PREFIX "${CMAKE_BINARY_DIR}/orocos_kdl_install")
set(_MJ_KDL_OROCOS_SRC "${MJ_KDL_OROCOS_KDL_DIR}")
if(NOT EXISTS "${_MJ_KDL_OROCOS_SRC}/orocos_kdl/CMakeLists.txt")
  message(FATAL_ERROR
    "No Orocos KDL source at ${_MJ_KDL_OROCOS_SRC}. Run "
    "'vcs import < mj_kdl_wrapper.repos', point MJ_KDL_OROCOS_KDL_DIR at a "
    "fork checkout, or set MJ_KDL_OROCOS_KDL_INSTALL_DIR. No system KDL is used.")
endif()
message(STATUS "Orocos KDL: building ${_MJ_KDL_OROCOS_SRC}")
ExternalProject_Add(orocos_kdl_ep
  DOWNLOAD_COMMAND ""
  SOURCE_DIR     "${_MJ_KDL_OROCOS_SRC}"
  SOURCE_SUBDIR  orocos_kdl
  CMAKE_ARGS
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
    -DCMAKE_INSTALL_PREFIX=${_MJ_KDL_OROCOS_PREFIX}
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
    -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
    -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
    # The Eigen of the wrapper: another one's types may be laid out differently.
    -DEigen3_DIR=${Eigen3_DIR}
    -DENABLE_TESTS=OFF
    -DENABLE_EXAMPLES=OFF
    # Same flags as the wrapper: Eigen's allocation ABI in KDL's headers must match its library.
    "-DCMAKE_C_FLAGS=${CMAKE_C_FLAGS}"
    "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}"
    "-DCMAKE_SHARED_LINKER_FLAGS=${CMAKE_SHARED_LINKER_FLAGS}"
  BUILD_BYPRODUCTS "${_MJ_KDL_OROCOS_PREFIX}/lib/liborocos-kdl.so"
)
# The install tree appears only at build time; the target's include dir must exist at configure.
file(MAKE_DIRECTORY "${_MJ_KDL_OROCOS_PREFIX}/include")
add_library(orocos-kdl SHARED IMPORTED GLOBAL)
set_target_properties(orocos-kdl PROPERTIES
  IMPORTED_LOCATION "${_MJ_KDL_OROCOS_PREFIX}/lib/liborocos-kdl.so"
  INTERFACE_INCLUDE_DIRECTORIES "${_MJ_KDL_OROCOS_PREFIX}/include"
  INTERFACE_LINK_LIBRARIES Eigen3::Eigen
)
get_target_property(_mj_kdl_eigen_inc Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
set(orocos_kdl_LIBRARIES    orocos-kdl)
set(orocos_kdl_INCLUDE_DIRS "${_MJ_KDL_OROCOS_PREFIX}/include" ${_mj_kdl_eigen_inc})
set(orocos_kdl_DIR          "secorolab fork (ExternalProject)")
endif()

message(STATUS "KDL    : ${orocos_kdl_LIBRARIES}")
message(STATUS "KDL inc: ${orocos_kdl_INCLUDE_DIRS}")
message(STATUS "KDL cfg: ${orocos_kdl_DIR}")


# The default stage is compiled in, so a scene needs no file at run time (installed, wheel).
set(_mj_kdl_stage_xml "${CMAKE_CURRENT_SOURCE_DIR}/assets/stage/default.xml")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_mj_kdl_stage_xml}")
file(READ "${_mj_kdl_stage_xml}" _mj_kdl_stage)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/default_stage.cpp.tmp"
  "namespace mj_kdl {\nextern const char *const kDefaultStageXml;\n"
  "const char *const kDefaultStageXml = R\"mjkdl(${_mj_kdl_stage})mjkdl\";\n}\n")
configure_file("${CMAKE_CURRENT_BINARY_DIR}/generated/default_stage.cpp.tmp"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/default_stage.cpp" COPYONLY)

configure_file(cmake/version.hpp.in
  "${CMAKE_CURRENT_BINARY_DIR}/generated/include/mj_kdl_wrapper/version.hpp" @ONLY)

# mj_kdl::version(), regenerated at every build so a commit since configuring shows in it.
set(MJ_KDL_VERSION_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/generated/version.cpp")
add_custom_target(mj_kdl_build_version
  COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
          -DVERSION=${PROJECT_VERSION} -DOUTPUT=${MJ_KDL_VERSION_SOURCE}
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/BuildVersion.cmake"
  BYPRODUCTS "${MJ_KDL_VERSION_SOURCE}"
  COMMENT "mj_kdl_wrapper version"
  VERBATIM
)

add_library(mj_kdl_wrapper SHARED
  src/mj_kdl_wrapper.cpp
  "${CMAKE_CURRENT_BINARY_DIR}/generated/default_stage.cpp"
  "${MJ_KDL_VERSION_SOURCE}"
)
add_dependencies(mj_kdl_wrapper mj_kdl_build_version)

target_include_directories(mj_kdl_wrapper PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated/include>
  $<INSTALL_INTERFACE:include>
)

# The installed package config recreates mujoco::mujoco, which cannot travel in the export.
target_link_libraries(mj_kdl_wrapper PUBLIC
  $<BUILD_INTERFACE:mujoco::mujoco>
  $<INSTALL_INTERFACE:mujoco::mujoco>
  ${orocos_kdl_LIBRARIES}
  # The installed fork's orocos-kdl target does not carry Eigen.
  Eigen3::Eigen
)
# DT_RPATH, not RUNPATH: LD_LIBRARY_PATH must not swap the KDL fork for a system liborocos-kdl
# with the same soname.
target_link_options(mj_kdl_wrapper PUBLIC "LINKER:--disable-new-dtags")
set_property(TARGET mj_kdl_wrapper APPEND PROPERTY BUILD_RPATH "${MUJOCO_LIB_DIR}")

# The KDL ExternalProject's headers and library exist only after its build step.
if(TARGET orocos_kdl_ep)
    add_dependencies(mj_kdl_wrapper orocos_kdl_ep)
endif()

target_compile_options(mj_kdl_wrapper PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(mj_kdl_wrapper PRIVATE
  MUJOCO_PLUGIN_DIR="${MJ_KDL_MUJOCO_PLUGIN_DIR}"
)
# dladdr() finds a mujoco_plugin directory installed next to the library.
target_link_libraries(mj_kdl_wrapper PRIVATE ${CMAKE_DL_LIBS})

# Read at runtime from the assets directory next to the library that asks: libmujoco_filament for
# its materials, the viewer library for Studio's fonts.
set(_MJ_KDL_MUJOCO_ASSETS "${mujoco_release_SOURCE_DIR}/bin/assets")
file(GLOB _MJ_KDL_STUDIO_FONTS "${_MJ_KDL_MUJOCO_ASSETS}/*.ttf")

if(MJ_KDL_RENDER_ENABLED)
    add_library(mj_kdl_render SHARED src/render.cpp)
    add_library(mj_kdl_wrapper::render ALIAS mj_kdl_render)
    set_target_properties(mj_kdl_render PROPERTIES EXPORT_NAME render)
    target_link_libraries(mj_kdl_render PUBLIC mj_kdl_wrapper)
    target_link_libraries(mj_kdl_render PRIVATE
      $<BUILD_INTERFACE:mj_kdl_mujoco_renderer> ${CMAKE_DL_LIBS})
    target_link_options(mj_kdl_render PRIVATE "${_MJ_KDL_HIDE_STATIC}")
    target_compile_options(mj_kdl_render PRIVATE -Wall -Wextra -Wpedantic)
    set_property(TARGET mj_kdl_render APPEND PROPERTY BUILD_RPATH "${MUJOCO_LIB_DIR}")
endif()

if(MJ_KDL_VIEWER_ENABLED)
    add_library(mj_kdl_viewer SHARED src/viewer.cpp)
    add_library(mj_kdl_wrapper::viewer ALIAS mj_kdl_viewer)
    set_target_properties(mj_kdl_viewer PROPERTIES EXPORT_NAME viewer)
    target_link_libraries(mj_kdl_viewer PUBLIC mj_kdl_wrapper mj_kdl_render)
    target_link_libraries(mj_kdl_viewer PRIVATE $<BUILD_INTERFACE:mj_kdl_mujoco_studio>)
    target_link_options(mj_kdl_viewer PRIVATE "${_MJ_KDL_HIDE_STATIC}")
    target_compile_options(mj_kdl_viewer PRIVATE -Wall -Wextra -Wpedantic)
    set_property(TARGET mj_kdl_viewer APPEND PROPERTY BUILD_RPATH "${MUJOCO_LIB_DIR}")
    file(COPY ${_MJ_KDL_STUDIO_FONTS} DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/assets")
endif()

set(MJ_KDL_WITH_ROS "AUTO" CACHE STRING "Build the camera_ros target: AUTO, ON, or OFF")
set_property(CACHE MJ_KDL_WITH_ROS PROPERTY STRINGS AUTO ON OFF)
set(MJ_KDL_ROS_ENABLED OFF)
if(NOT MJ_KDL_WITH_ROS STREQUAL "OFF")
    set(_mj_kdl_ros_packages rclcpp sensor_msgs image_transport rosgraph_msgs)
    set(MJ_KDL_ROS_ENABLED ON)
    foreach(_package IN LISTS _mj_kdl_ros_packages)
        if(MJ_KDL_WITH_ROS STREQUAL "AUTO")
            find_package(${_package} QUIET)
        else()
            find_package(${_package} REQUIRED)
        endif()
        if(NOT ${_package}_FOUND)
            set(MJ_KDL_ROS_ENABLED OFF)
        endif()
    endforeach()
endif()
if(MJ_KDL_ROS_ENABLED)
    add_library(mj_kdl_camera_ros SHARED src/camera_ros.cpp)
    add_library(mj_kdl_wrapper::camera_ros ALIAS mj_kdl_camera_ros)
    set_target_properties(mj_kdl_camera_ros PROPERTIES EXPORT_NAME camera_ros)
    target_link_libraries(mj_kdl_camera_ros PUBLIC
      mj_kdl_wrapper
      rclcpp::rclcpp
      image_transport::image_transport
      ${sensor_msgs_TARGETS}
      ${rosgraph_msgs_TARGETS}
    )
    # image_transport 6 (Kilted and later) takes node interfaces and an rclcpp::QoS, and
    # deprecates the rclcpp::Node * / rmw_qos_profile_t overload that 5 (Jazzy) only has.
    if(image_transport_VERSION VERSION_GREATER_EQUAL 6)
        target_compile_definitions(mj_kdl_camera_ros PRIVATE MJ_KDL_IMAGE_TRANSPORT_QOS)
    endif()
    target_compile_options(mj_kdl_camera_ros PRIVATE -Wall -Wextra -Wpedantic)
    message(STATUS "ROS    : camera_ros enabled (mj_kdl_wrapper::camera_ros)")
else()
    message(STATUS "ROS    : rclcpp/sensor_msgs/image_transport/rosgraph_msgs not found; "
      "camera_ros not built")
endif()

option(BUILD_PYTHON_BINDINGS "Build Python bindings" OFF)
if(BUILD_PYTHON_BINDINGS)
    # The wheel bundles no libmujoco: it loads the sibling mujoco pip package's, at ../mujoco.
    set_target_properties(mj_kdl_wrapper PROPERTIES
      BUILD_RPATH "${MUJOCO_LIB_DIR}"
      INSTALL_RPATH "$ORIGIN;$ORIGIN/../mujoco"
    )

    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
          COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
          OUTPUT_VARIABLE _pybind11_cmake_dir
          OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_QUIET
        )
        if(_pybind11_cmake_dir)
            list(APPEND CMAKE_PREFIX_PATH "${_pybind11_cmake_dir}")
        endif()
        find_package(pybind11 CONFIG REQUIRED)
    endif()

    # An external KDL brings its own PyKDL: exactly one copy per process.
    if(_MJ_KDL_BUILD_OROCOS_KDL)
        # python_orocos_kdl find_package()s an installed orocos_kdl, hence DEPENDS orocos_kdl_ep.
        set(_MJ_KDL_PYKDL_INSTALL "${CMAKE_BINARY_DIR}/python_orocos_kdl_install")
        ExternalProject_Add(pykdl_ep
          DEPENDS          orocos_kdl_ep
          SOURCE_DIR       "${_MJ_KDL_OROCOS_SRC}"
          SOURCE_SUBDIR    python_orocos_kdl
          DOWNLOAD_COMMAND ""
          CMAKE_ARGS
            -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
            -DCMAKE_INSTALL_PREFIX=${_MJ_KDL_PYKDL_INSTALL}
            -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
            -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
            -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
            -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
            -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
            -DCMAKE_PREFIX_PATH=${_MJ_KDL_OROCOS_PREFIX}
            -DEigen3_DIR=${Eigen3_DIR}
            # As for orocos_kdl_ep.
            "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}"
            -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
            -Dpybind11_DIR=${pybind11_DIR}
            -DPYTHON_SITE_PACKAGES_INSTALL_DIR=.
            "-DCMAKE_INSTALL_RPATH=\$ORIGIN/mj_kdl_wrapper"
            # DT_RPATH, as for the wrapper: LD_LIBRARY_PATH must not swap in a system KDL.
            -DCMAKE_MODULE_LINKER_FLAGS=-Wl,--disable-new-dtags
            -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags
          UPDATE_DISCONNECTED TRUE
        )
        # FILES_MATCHING globs at install time, after both ExternalProject builds have run.
        install(DIRECTORY "${_MJ_KDL_PYKDL_INSTALL}/"
          DESTINATION .
          FILES_MATCHING PATTERN "PyKDL*.so"
        )
        install(FILES licenses/LGPL-2.1.txt licenses/KDL_SOURCE.txt
          DESTINATION .
        )
        install(DIRECTORY "${_MJ_KDL_OROCOS_PREFIX}/lib/"
          DESTINATION mj_kdl_wrapper
          FILES_MATCHING PATTERN "liborocos-kdl.so*"
        )
        install(FILES licenses/LGPL-2.1.txt licenses/KDL_SOURCE.txt
          DESTINATION mj_kdl_wrapper
        )
    endif()

    pybind11_add_module(_mj_kdl_wrapper
      python/src/bindings.cpp
    )
    target_link_libraries(_mj_kdl_wrapper PRIVATE mj_kdl_wrapper)
    # Python views and records through the same C++ viewer and recorder, not a second UI.
    foreach(_component render viewer)
        if(TARGET mj_kdl_${_component})
            string(TOUPPER "${_component}" _component_upper)
            target_link_libraries(_mj_kdl_wrapper PRIVATE mj_kdl_${_component})
            target_compile_definitions(_mj_kdl_wrapper PRIVATE
              MJ_KDL_PYTHON_${_component_upper})
            set_target_properties(mj_kdl_${_component} PROPERTIES
              INSTALL_RPATH "$ORIGIN;$ORIGIN/../mujoco")
            install(TARGETS mj_kdl_${_component}
              LIBRARY DESTINATION mj_kdl_wrapper
              RUNTIME DESTINATION mj_kdl_wrapper
            )
        endif()
    endforeach()
    if(TARGET mj_kdl_viewer)
        install(FILES ${_MJ_KDL_STUDIO_FONTS} DESTINATION mj_kdl_wrapper/assets)
    endif()
    if(TARGET orocos_kdl_ep)
        # bindings.cpp includes KDL headers produced by the ExternalProject.
        add_dependencies(_mj_kdl_wrapper orocos_kdl_ep)
    endif()
    target_compile_features(_mj_kdl_wrapper PRIVATE cxx_std_20)
    target_compile_options(_mj_kdl_wrapper PRIVATE -Wall -Wextra -Wpedantic)
    # The module calls MuJoCo directly and DT_RUNPATH is not transitive: it needs ../mujoco too.
    set_target_properties(_mj_kdl_wrapper PROPERTIES
      BUILD_RPATH "$<TARGET_FILE_DIR:mj_kdl_wrapper>"
      INSTALL_RPATH "$ORIGIN;$ORIGIN/../mujoco"
    )
    install(TARGETS _mj_kdl_wrapper
      LIBRARY DESTINATION mj_kdl_wrapper
      RUNTIME DESTINATION mj_kdl_wrapper
    )
    install(TARGETS mj_kdl_wrapper
      LIBRARY DESTINATION mj_kdl_wrapper
      RUNTIME DESTINATION mj_kdl_wrapper
    )
    install(FILES
      NOTICE
      THIRD_PARTY_LICENSES.md
      licenses/Apache-2.0.txt
      licenses/Robotiq-2F85-BSD-2-Clause.txt
      licenses/Kinova-Gen3-BSD-3-Clause.txt
      DESTINATION mj_kdl_wrapper
    )
    # Installed, not mapped in by pyproject: a wheel mapping above this package leaks sys.path.
    install(DIRECTORY assets/
      DESTINATION mj_kdl_wrapper/assets
    )
    # libmujoco and its plugins are not bundled: the mujoco pip package loads them.
endif()

option(BUILD_EXAMPLES "Build examples" ON)
if(BUILD_EXAMPLES AND MJ_KDL_VIEWER_ENABLED)
    add_subdirectory(src/examples)
elseif(BUILD_EXAMPLES)
    message(STATUS "examples: not built, they open the viewer (MJ_KDL_WITH_VIEWER)")
endif()

option(BUILD_TESTS "Build and register tests with CTest" ON)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()

option(BUILD_DOCS "Generate HTML documentation with Doxygen" OFF)
if(BUILD_DOCS)
    find_package(Doxygen REQUIRED)

    set(MJ_KDL_KDL_DOXYGEN_INPUT_DIRS)
    set(_mj_kdl_kdl_tag_depends)
    if(_MJ_KDL_BUILD_OROCOS_KDL)
        # The fork's headers exist only once orocos_kdl_ep has installed them.
        set(MJ_KDL_KDL_DOXYGEN_INPUT_DIRS "${_MJ_KDL_OROCOS_PREFIX}/include/kdl")
        set(_mj_kdl_kdl_tag_depends orocos_kdl_ep)
    else()
        foreach(_kdl_inc IN LISTS orocos_kdl_INCLUDE_DIRS)
            if(EXISTS "${_kdl_inc}/kdl/chain.hpp")
                list(APPEND MJ_KDL_KDL_DOXYGEN_INPUT_DIRS "${_kdl_inc}/kdl")
            endif()
        endforeach()
    endif()

    set(MJ_KDL_DOCS_DEPENDS)
    set(MJ_KDL_DOXYGEN_TAGFILES)
    if(MJ_KDL_KDL_DOXYGEN_INPUT_DIRS)
        list(REMOVE_DUPLICATES MJ_KDL_KDL_DOXYGEN_INPUT_DIRS)
        string(REPLACE ";" " " MJ_KDL_KDL_DOXYGEN_INPUTS "${MJ_KDL_KDL_DOXYGEN_INPUT_DIRS}")
        set(MJ_KDL_KDL_TAG_FILE "${CMAKE_CURRENT_BINARY_DIR}/docs/kdl.tag")
        configure_file(
          ${CMAKE_CURRENT_SOURCE_DIR}/docs/doxygen/Doxyfile.kdl.in
          ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile.kdl
          @ONLY
        )
        add_custom_command(
          OUTPUT ${MJ_KDL_KDL_TAG_FILE}
          # Doxygen creates only the last level of HTML_OUTPUT (html/kdl).
          COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/docs/html
          COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile.kdl
          DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile.kdl ${_mj_kdl_kdl_tag_depends}
          WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
          COMMENT "Generating Orocos KDL Doxygen tag file..."
          VERBATIM
        )
        list(APPEND MJ_KDL_DOCS_DEPENDS ${MJ_KDL_KDL_TAG_FILE})
        set(MJ_KDL_DOXYGEN_TAGFILES "${MJ_KDL_KDL_TAG_FILE}=kdl/")
        message(STATUS "Doxygen KDL tag input: ${MJ_KDL_KDL_DOXYGEN_INPUT_DIRS}")
    else()
        message(WARNING
          "Doxygen: KDL headers were not found; external KDL symbols will not be resolved")
    endif()

    configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/docs/doxygen/Doxyfile.in
    ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile
    @ONLY
  )

    add_custom_target(docs
    DEPENDS ${MJ_KDL_DOCS_DEPENDS}
    COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile
    COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${CMAKE_CURRENT_SOURCE_DIR}/docs/screenshots
      ${CMAKE_CURRENT_BINARY_DIR}/docs/html/docs/screenshots
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Generating API documentation with Doxygen..."
    VERBATIM
  )
    message(STATUS "Doxygen: docs target enabled (run: cmake --build build --target docs)")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(_MJ_KDL_INSTALL_CPP_PACKAGE_DEFAULT ON)
if(DEFINED SKBUILD)
  set(_MJ_KDL_INSTALL_CPP_PACKAGE_DEFAULT OFF)
endif()
option(
  MJ_KDL_INSTALL_CPP_PACKAGE
  "Install the C++ library, headers, and CMake package config"
  ${_MJ_KDL_INSTALL_CPP_PACKAGE_DEFAULT}
)
# OFF keeps KDL out of a shared prefix (e.g. /usr/local), where it could shadow a distro KDL.
option(
  MJ_KDL_INSTALL_BUNDLED_KDL
  "Install the built Orocos KDL fork into the prefix so the install is self-contained"
  ON
)

if(MJ_KDL_INSTALL_CPP_PACKAGE)
    install(TARGETS mj_kdl_wrapper
      EXPORT mj_kdl_wrapperTargets
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
    foreach(_component mj_kdl_render mj_kdl_viewer mj_kdl_camera_ros)
        if(TARGET ${_component})
            install(TARGETS ${_component}
              EXPORT mj_kdl_wrapperTargets
              RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
              LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
              ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            )
        endif()
    endforeach()
    # The prefix carries MuJoCo's libraries, headers, plugins and assets.
    install(FILES "${_MJ_KDL_MUJOCO_LIB}" DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(CODE "file(CREATE_LINK libmujoco.so.${MJ_KDL_MUJOCO_VERSION}
      \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/libmujoco.so\" SYMBOLIC)")
    # Its render and studio headers need libraries the prefix does not have.
    install(DIRECTORY "${mujoco_release_SOURCE_DIR}/include/mujoco"
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
      FILES_MATCHING PATTERN "*.h"
      PATTERN "render" EXCLUDE
      PATTERN "studio" EXCLUDE
    )
    install(DIRECTORY "${MJ_KDL_MUJOCO_PLUGIN_DIR}"
      DESTINATION ${CMAKE_INSTALL_LIBDIR}
      FILES_MATCHING PATTERN "*.so"
    )
    if(MJ_KDL_RENDER_ENABLED)
        install(FILES "${MUJOCO_LIB_DIR}/libmujoco_filament.so"
          DESTINATION ${CMAKE_INSTALL_LIBDIR})
        install(DIRECTORY "${_MJ_KDL_MUJOCO_ASSETS}" DESTINATION ${CMAKE_INSTALL_LIBDIR})
    endif()
    # The C++ install ships no robot assets, so only the licenses of what it compiles in.
    install(FILES
      LICENSE
      NOTICE
      THIRD_PARTY_LICENSES.md
      licenses/Apache-2.0.txt
      DESTINATION ${CMAKE_INSTALL_DOCDIR}
    )
    # Consumers read the bundled models from the user cache, not the prefix.
    if(_MJ_KDL_CACHE_ROOT)
        install(DIRECTORY assets/ DESTINATION "${_MJ_KDL_CACHE_ROOT}/assets")
        install(FILES
          licenses/Robotiq-2F85-BSD-2-Clause.txt
          licenses/Kinova-Gen3-BSD-3-Clause.txt
          DESTINATION "${_MJ_KDL_CACHE_ROOT}/assets"
        )
    endif()
    install(FILES include/mj_kdl_wrapper/mj_kdl_wrapper.hpp
      "${CMAKE_CURRENT_BINARY_DIR}/generated/include/mj_kdl_wrapper/version.hpp"
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mj_kdl_wrapper
    )
    foreach(_header render viewer camera_ros)
        if(TARGET mj_kdl_wrapper::${_header})
            install(FILES include/mj_kdl_wrapper/${_header}.hpp
              DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mj_kdl_wrapper
            )
        endif()
    endforeach()
    if(TARGET mj_kdl_wrapper::camera_ros)
        install(FILES include/mj_kdl_wrapper/clock_ros.hpp
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mj_kdl_wrapper
        )
    endif()

    # libmujoco sits next to the libraries; KDL is either bundled ($ORIGIN, below) or loaded
    # from its own prefix.
    foreach(_lib mj_kdl_wrapper mj_kdl_render mj_kdl_viewer)
        if(TARGET ${_lib})
            set_property(TARGET ${_lib} APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
        endif()
    endforeach()
    set(_mj_kdl_kdl_dir "")
    if(NOT _MJ_KDL_BUILD_OROCOS_KDL)
        get_target_property(_mj_kdl_kdl_type orocos-kdl TYPE)
        if(_mj_kdl_kdl_type MATCHES "SHARED_LIBRARY|UNKNOWN_LIBRARY")
            get_target_property(_mj_kdl_kdl_location orocos-kdl LOCATION)
            get_filename_component(_mj_kdl_kdl_dir "${_mj_kdl_kdl_location}" DIRECTORY)
            set_property(TARGET mj_kdl_wrapper APPEND PROPERTY INSTALL_RPATH "${_mj_kdl_kdl_dir}")
        endif()
    elseif(NOT MJ_KDL_INSTALL_BUNDLED_KDL)
        message(WARNING
          "MJ_KDL_INSTALL_BUNDLED_KDL=OFF: the installed library has no path to the KDL fork; "
          "the loader then takes the first liborocos-kdl it finds, possibly a system one.")
    endif()
    if(TARGET mj_kdl_camera_ros)
        set_property(TARGET mj_kdl_camera_ros APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
        if(_mj_kdl_kdl_dir)
            set_property(TARGET mj_kdl_camera_ros APPEND PROPERTY
              INSTALL_RPATH "${_mj_kdl_kdl_dir}")
        endif()
    endif()
    set(_MJ_KDL_KDL_IN_PREFIX OFF)
    if(MJ_KDL_INSTALL_BUNDLED_KDL AND _MJ_KDL_BUILD_OROCOS_KDL)
        set(_MJ_KDL_KDL_IN_PREFIX ON)
        install(DIRECTORY "${_MJ_KDL_OROCOS_PREFIX}/"
          DESTINATION .
          USE_SOURCE_PERMISSIONS
        )
        install(FILES licenses/LGPL-2.1.txt licenses/KDL_SOURCE.txt
          DESTINATION ${CMAKE_INSTALL_DOCDIR}
        )
        set_property(TARGET mj_kdl_wrapper APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
    endif()

    # KDL flags come from the fork's orocos-kdl.pc; an external KDL also needs its rpath here.
    file(RELATIVE_PATH _MJ_KDL_PC_PREFIX
      "${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig" "${CMAKE_INSTALL_PREFIX}")
    string(REGEX REPLACE "/$" "" _MJ_KDL_PC_PREFIX "${_MJ_KDL_PC_PREFIX}")
    set(_MJ_KDL_PC_KDL_RPATH "")
    if(_mj_kdl_kdl_dir)
        set(_MJ_KDL_PC_KDL_RPATH "-Wl,-rpath,${_mj_kdl_kdl_dir}")
    endif()
    configure_file(cmake/mj_kdl_wrapper.pc.in
      ${CMAKE_CURRENT_BINARY_DIR}/mj_kdl_wrapper.pc @ONLY)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/mj_kdl_wrapper.pc
      DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
    )

    install(EXPORT mj_kdl_wrapperTargets
      FILE mj_kdl_wrapperTargets.cmake
      NAMESPACE mj_kdl_wrapper::
      DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mj_kdl_wrapper
    )

    configure_package_config_file(
      cmake/mj_kdl_wrapperConfig.cmake.in
      ${CMAKE_CURRENT_BINARY_DIR}/mj_kdl_wrapperConfig.cmake
      INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mj_kdl_wrapper
    )

    write_basic_package_version_file(
      ${CMAKE_CURRENT_BINARY_DIR}/mj_kdl_wrapperConfigVersion.cmake
      VERSION ${PROJECT_VERSION}
      COMPATIBILITY SameMinorVersion
    )

    install(FILES
      ${CMAKE_CURRENT_BINARY_DIR}/mj_kdl_wrapperConfig.cmake
      ${CMAKE_CURRENT_BINARY_DIR}/mj_kdl_wrapperConfigVersion.cmake
      DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mj_kdl_wrapper
    )
endif()
