# Embeddable targets, kept compatible with callers that include this file directly.
get_filename_component(SPIRV2AIR_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
# SPIRV2AIR_BUILD_TRANSLATOR=OFF builds only the AIR libraries without SPIRV-Headers or SPIRV-Tools.
if(NOT DEFINED SPIRV2AIR_BUILD_TRANSLATOR)
  set(SPIRV2AIR_BUILD_TRANSLATOR ON)
endif()
if(SPIRV2AIR_BUILD_TRANSLATOR AND NOT TARGET spirv2air)
  if(NOT SPIRV2AIR_SPIRV_HEADERS_DIR)
    find_path(SPIRV2AIR_SPIRV_HEADERS_DIR spirv/unified1/spirv.hpp
              PATHS /opt/homebrew/include /usr/local/include)
  endif()
  set(s2a_spirv_header "${SPIRV2AIR_SPIRV_HEADERS_DIR}/spirv/unified1/spirv.hpp")
  if(NOT EXISTS "${s2a_spirv_header}")
    message(FATAL_ERROR "SPIRV-Headers were not found. "
      "Set SPIRV2AIR_SPIRV_HEADERS_DIR to the SPIRV-Headers include directory.")
  endif()
  file(STRINGS "${s2a_spirv_header}" s2a_fma_enums
    REGEX "^[ 	]*(OpFmaKHR|CapabilityFMAKHR)[ 	]*=")
  if(NOT s2a_fma_enums MATCHES "OpFmaKHR[ 	]*=" OR
     NOT s2a_fma_enums MATCHES "CapabilityFMAKHR[ 	]*=")
    message(FATAL_ERROR "SPIRV-Headers at '${SPIRV2AIR_SPIRV_HEADERS_DIR}' do not support SPV_KHR_fma. "
      "Set SPIRV2AIR_SPIRV_HEADERS_DIR to the include directory of a compatible release (e.g. vulkan-sdk-1.4.357.0).")
  endif()
endif()
if(NOT DEFINED SPIRV2AIR_ENABLE_DIAGNOSTICS)
  set(SPIRV2AIR_ENABLE_DIAGNOSTICS ON)
endif()
option(SPIRV2AIR_ENABLE_VERIFY "Verify IR structure and dominance after optimization" OFF)

if(NOT TARGET mtlb)
  add_library(mtlb STATIC "${SPIRV2AIR_ROOT}/src/metallib/metallib.cpp")
  target_include_directories(mtlb PUBLIC
    $<BUILD_INTERFACE:${SPIRV2AIR_ROOT}/src> $<INSTALL_INTERFACE:include>)
  target_compile_features(mtlb PUBLIC cxx_std_17)
endif()
if(NOT TARGET airbc)
  add_library(airbc STATIC "${SPIRV2AIR_ROOT}/src/airbc/airbc.cpp")
  target_include_directories(airbc PUBLIC
    $<BUILD_INTERFACE:${SPIRV2AIR_ROOT}/src/airbc> $<INSTALL_INTERFACE:include/airbc>)
  target_compile_features(airbc PUBLIC cxx_std_17)
endif()
if(SPIRV2AIR_BUILD_TRANSLATOR AND NOT TARGET spirv2air)
  if(NOT SPIRV2AIR_SPIRV_TOOLS_TARGET)
    if(NOT TARGET SPIRV-Tools-opt)
      find_package(SPIRV-Tools-opt CONFIG REQUIRED)
    endif()
    set(SPIRV2AIR_SPIRV_TOOLS_TARGET SPIRV-Tools-opt)
  endif()
  add_library(spirv2air STATIC
    "${SPIRV2AIR_ROOT}/src/spirv2air/translate.cpp"
    "${SPIRV2AIR_ROOT}/src/spirv2air/prepare.cpp"
    "${SPIRV2AIR_ROOT}/src/spirv2air/mem2reg.cpp"
    "${SPIRV2AIR_ROOT}/src/spirv2air/scalarize.cpp"
    "${SPIRV2AIR_ROOT}/src/spirv2air/cse.cpp"
    "${SPIRV2AIR_ROOT}/src/spirv2air/instsimplify.cpp"
    "${SPIRV2AIR_ROOT}/src/spirv2air/simplifycfg.cpp"
    "${SPIRV2AIR_ROOT}/src/spirv2air/jumpthread.cpp"
    "${SPIRV2AIR_ROOT}/src/spirv2air/cleanup.cpp"
    "${SPIRV2AIR_ROOT}/src/spirv2air/branchfold.cpp")
  target_include_directories(spirv2air PUBLIC
    $<BUILD_INTERFACE:${SPIRV2AIR_ROOT}/src/spirv2air> $<INSTALL_INTERFACE:include/spirv2air>
    PRIVATE "${SPIRV2AIR_ROOT}/src" "${SPIRV2AIR_SPIRV_HEADERS_DIR}")
  target_compile_features(spirv2air PUBLIC cxx_std_17)
  # Prefer the dependency's SPIRV-Tools headers so parser struct layouts match the linked library.
  set_property(TARGET spirv2air PROPERTY NO_SYSTEM_FROM_IMPORTED TRUE)
  target_compile_definitions(spirv2air PRIVATE
    $<$<BOOL:${SPIRV2AIR_ENABLE_VERIFY}>:SPIRV2AIR_ENABLE_VERIFY>
    $<$<BOOL:${SPIRV2AIR_ENABLE_DIAGNOSTICS}>:SPIRV2AIR_ENABLE_DIAGNOSTICS>)
  target_link_libraries(spirv2air PRIVATE airbc mtlb ${SPIRV2AIR_SPIRV_TOOLS_TARGET})
endif()
foreach(name mtlb airbc spirv2air)
  if(TARGET ${name} AND NOT TARGET spirv2air::${name})
    add_library(spirv2air::${name} ALIAS ${name})
  endif()
endforeach()
