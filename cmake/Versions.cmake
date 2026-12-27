set(MJ_KDL_VERSION "0.6.0")
# Must match the tag mj_kdl_wrapper.repos checks out into third_party/mujoco.
set(MJ_KDL_MUJOCO_VERSION "4.2.0")
# Of the release archives, from the .sha256 files published beside them.
set(MJ_KDL_MUJOCO_SHA256_x86_64 "dcee29be206ff8a6505e976c92276943eefc5b7dc74a5ff3cd2522ef03df3152")
set(MJ_KDL_MUJOCO_SHA256_aarch64 "0c4d33b02f9089bfa3b935b5801e53fedd5907aed27a776e8ace91b0f8c18db8")
set(MJ_KDL_GOOGLETEST_GIT_TAG "v1.15.2")

# MuJoCo's encoding (its VERSIONING.md): X * 1e6 + Y * 1e3 + Z.
if(NOT MJ_KDL_VERSION MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)$")
  message(FATAL_ERROR "Invalid MJ_KDL_VERSION: ${MJ_KDL_VERSION}")
endif()
math(
  EXPR
  MJ_KDL_VERSION_HEADER
  "${CMAKE_MATCH_1} * 1000000 + ${CMAKE_MATCH_2} * 1000 + ${CMAKE_MATCH_3}"
)

if(NOT MJ_KDL_MUJOCO_VERSION MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)$")
  message(FATAL_ERROR "Invalid MJ_KDL_MUJOCO_VERSION: ${MJ_KDL_MUJOCO_VERSION}")
endif()

set(MJ_KDL_MUJOCO_VERSION_MAJOR "${CMAKE_MATCH_1}")
set(MJ_KDL_MUJOCO_VERSION_MINOR "${CMAKE_MATCH_2}")
set(MJ_KDL_MUJOCO_VERSION_PATCH "${CMAKE_MATCH_3}")
math(
  EXPR
  MJ_KDL_MUJOCO_VERSION_HEADER
  "${MJ_KDL_MUJOCO_VERSION_MAJOR} * 1000000 + ${MJ_KDL_MUJOCO_VERSION_MINOR} * 1000
   + ${MJ_KDL_MUJOCO_VERSION_PATCH}"
)
