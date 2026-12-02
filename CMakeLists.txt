cmake_minimum_required(VERSION 3.20)
project(spirv2air VERSION 1.0.9 LANGUAGES CXX)
if(NOT APPLE)
  message(FATAL_ERROR "This version requires the macOS SDK (CommonCrypto).")
endif()
set(SPIRV2AIR_TOP_LEVEL OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(SPIRV2AIR_TOP_LEVEL ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
  endif()
  include(CTest)
endif()
include(CMakeDependentOption)
option(SPIRV2AIR_BUILD_TRANSLATOR "Build the SPIR-V translator (needs SPIRV-Headers); OFF builds only airbc, mtlb and airkit" ON)
cmake_dependent_option(SPIRV2AIR_BUILD_CLI "Build the command-line translator" ${SPIRV2AIR_TOP_LEVEL}
                       SPIRV2AIR_BUILD_TRANSLATOR OFF)
cmake_dependent_option(SPIRV2AIR_BUILD_TESTS "Build hand-written tests" ${SPIRV2AIR_TOP_LEVEL}
                       SPIRV2AIR_BUILD_TRANSLATOR OFF)
option(SPIRV2AIR_BUILD_GPU_TESTS "Build tests that require a Metal device" ON)
cmake_dependent_option(SPIRV2AIR_BUILD_AMBER_RUNNER "Build the Amber compute conformance runner (needs a Metal device)" OFF
                       SPIRV2AIR_BUILD_TRANSLATOR OFF)
include(cmake/spirv2air.cmake)
if(NOT TARGET airkit)
  add_library(airkit STATIC src/airkit/airkit.cpp)
  target_include_directories(airkit PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src> $<INSTALL_INTERFACE:include>)
  target_compile_features(airkit PUBLIC cxx_std_17)
  target_link_libraries(airkit PUBLIC airbc mtlb)
endif()
if(NOT TARGET spirv2air::airkit)
  add_library(spirv2air::airkit ALIAS airkit)
endif()
if(SPIRV2AIR_BUILD_CLI)
  add_executable(spirv2air_cli tools/spirv2air_cli.cpp)
  target_link_libraries(spirv2air_cli PRIVATE spirv2air)
endif()

if(SPIRV2AIR_BUILD_AMBER_RUNNER)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 17)
  add_executable(amber_runner tests/amber/amber_runner.mm)
  target_link_libraries(amber_runner PRIVATE spirv2air "-framework Metal" "-framework Foundation")
  target_compile_options(amber_runner PRIVATE -fobjc-arc)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(s2a_installed airbc mtlb airkit)
if(SPIRV2AIR_BUILD_TRANSLATOR)
  list(APPEND s2a_installed spirv2air)
  install(FILES src/spirv2air/spirv2air.h DESTINATION include/spirv2air)
endif()
install(TARGETS ${s2a_installed} EXPORT spirv2airTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(SPIRV2AIR_BUILD_CLI)
  install(TARGETS spirv2air_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(FILES src/airbc/airbc.h DESTINATION include/airbc)
install(FILES src/airkit/airkit.h DESTINATION include/airkit)
install(FILES src/metallib/metallib.h DESTINATION include/metallib)
set(package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/spirv2air")
install(EXPORT spirv2airTargets FILE spirv2airTargets.cmake NAMESPACE spirv2air:: DESTINATION ${package_dir})
configure_package_config_file(cmake/spirv2airConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/spirv2airConfig.cmake" INSTALL_DESTINATION ${package_dir})
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/spirv2airConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/spirv2airConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/spirv2airConfigVersion.cmake" DESTINATION ${package_dir})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/spirv2air)

if(BUILD_TESTING AND SPIRV2AIR_BUILD_TESTS)
  find_program(SPIRV_AS spirv-as REQUIRED)
  set(s2a_fma_probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/spirv2air-fma-probe.spv")
  execute_process(
    COMMAND "${SPIRV_AS}" --target-env vulkan1.3
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/compute/half_arithmetic.comp.spvasm" -o "${s2a_fma_probe}"
    RESULT_VARIABLE s2a_fma_result ERROR_VARIABLE s2a_fma_error
    OUTPUT_QUIET ERROR_STRIP_TRAILING_WHITESPACE)
  file(REMOVE "${s2a_fma_probe}")
  if(NOT s2a_fma_result STREQUAL "0")
    message(FATAL_ERROR "spirv-as at '${SPIRV_AS}' could not assemble the SPV_KHR_fma test fixture "
      "(${s2a_fma_result}). Set SPIRV_AS to a compatible spirv-as (e.g. from vulkan-sdk-1.4.357.0).\n"
      "${s2a_fma_error}")
  endif()
  function(assemble name source environment)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/test-data/${name}.spv")
    add_custom_command(OUTPUT "${output}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/test-data"
      COMMAND "${SPIRV_AS}" --target-env "${environment}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/${source}" -o "${output}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/${source}" VERBATIM)
    set(${name}_SPV "${output}" PARENT_SCOPE)
  endfunction()
  assemble(ids compute/ids.spvasm vulkan1.1)
  assemble(shared compute/shared.spvasm vulkan1.0)
  assemble(atomics compute/atomics.spvasm vulkan1.1)
  assemble(fetch compute/fetch.spvasm vulkan1.0)
  assemble(bits compute/bits.spvasm vulkan1.1)
  assemble(ieee compute/ieee.spvasm vulkan1.1)
  assemble(half_constants compute/half_constants.comp.spvasm vulkan1.3)
  assemble(half_arithmetic compute/half_arithmetic.comp.spvasm vulkan1.3)
  assemble(half_fsign_reject compute/half_fsign_reject.comp.spvasm vulkan1.3)
  assemble(replicated_composites compute/replicated_composites.comp.spvasm vulkan1.3)
  assemble(grouped_half_rounding frag/grouped_half_rounding.frag.spvasm vulkan1.3)
  assemble(pack compute/pack.spvasm vulkan1.1)
  assemble(strictmul compute/strictmul.spvasm vulkan1.1)
  assemble(strictmul_none compute/strictmul_none.spvasm spv1.3)
  assemble(integer compute/integer.spvasm vulkan1.2)
  assemble(float_math compute/float_math.spvasm vulkan1.1)
  assemble(packing compute/packing.spvasm vulkan1.1)
  assemble(atomic_extra compute/atomic_extra.spvasm vulkan1.1)
  assemble(tables compute/tables.spvasm vulkan1.1)
  assemble(lanes compute/lanes.spvasm vulkan1.1)
  assemble(image_write compute/image_write.spvasm vulkan1.1)
  assemble(direct_stencil frag/direct_stencil.frag.spvasm vulkan1.1)
  assemble(direct_half frag/direct_half.frag.spvasm vulkan1.1)
  assemble(dispatch dispatch/dispatch.spvasm vulkan1.1)
  assemble(quad tess/quad.tese.spvasm vulkan1.1)
  assemble(triangle tess/triangle.tese.spvasm vulkan1.1)
  assemble(cull cull/cull.vert.spvasm vulkan1.1)
  assemble(sample frag/sample.frag.spvasm vulkan1.1)
  assemble(feedback frag/feedback.frag.spvasm vulkan1.1)
  assemble(demote frag/demote.frag.spvasm vulkan1.1)
  assemble(fma frag/fma.frag.spvasm vulkan1.1)
  assemble(strict_math frag/strict_math.frag.spvasm spv1.3)
  assemble(strict_fma frag/strict_fma.frag.spvasm spv1.3)
  assemble(flat_vert frag/flat.vert.spvasm vulkan1.1)
  assemble(flat_frag frag/flat.frag.spvasm vulkan1.1)
  assemble(narrow frag/narrow.frag.spvasm vulkan1.1)
  assemble(barycentric frag/barycentric.frag.spvasm vulkan1.1)
  assemble(interpolate frag/interpolate.frag.spvasm vulkan1.1)
  assemble(rastercentroid frag/rastercentroid.frag.spvasm vulkan1.1)
  assemble(ordered frag/ordered.frag.spvasm vulkan1.1)
  assemble(dropped frag/dropped.frag.spvasm vulkan1.1)
  assemble(intnoflat frag/intnoflat.frag.spvasm vulkan1.1)
  assemble(keepbranch frag/keepbranch.frag.spvasm vulkan1.1)
  assemble(layer2da tex/layer2da.frag.spvasm vulkan1.1)
  assemble(tex2d tex/tex2d.frag.spvasm vulkan1.1)
  assemble(cube tex/cube.frag.spvasm vulkan1.1)
  assemble(cubearray tex/cubearray.frag.spvasm vulkan1.1)
  assemble(tex3d tex/tex3d.frag.spvasm vulkan1.1)
  assemble(layer2dagrad tex/layer2dagrad.frag.spvasm vulkan1.1)
  assemble(cubegrad tex/cubegrad.frag.spvasm vulkan1.1)
  assemble(tex3dgrad tex/tex3dgrad.frag.spvasm vulkan1.1)
  assemble(lodbias tex/lodbias.frag.spvasm vulkan1.1)
  assemble(mathieee math/ieee.frag.spvasm vulkan1.1)
  assemble(glslext_comp math/glsl_ext.comp.spvasm vulkan1.1)
  assemble(glslext_frag math/glsl_ext.frag.spvasm vulkan1.1)
  assemble(guard_frag math/guard.frag.spvasm vulkan1.1)
  assemble(guard_vert math/guard.vert.spvasm vulkan1.1)
  assemble(guard_comp math/guard.comp.spvasm vulkan1.1)
  assemble(forward_vert frag/forward.vert.spvasm vulkan1.1)
  assemble(fetchstate fc/fetchstate.frag.spvasm vulkan1.1)
  assemble(tilecull tilecull/tilecull.vert.spvasm vulkan1.1)
  assemble(offline_local_copy offline/local_copy.comp.spvasm vulkan1.3)
  assemble(local_copy_alignment compute/local_copy_alignment.comp.spvasm vulkan1.3)
  assemble(local_copy_bool_vector compute/local_copy_bool_vector.comp.spvasm vulkan1.3)
  assemble(offline_expect_assume offline/expect_assume.comp.spvasm vulkan1.3)
  assemble(offline_intel_integer offline/intel_integer.comp.spvasm vulkan1.3)
  assemble(offline_device_index offline/device_index.comp.spvasm vulkan1.3)
  assemble(offline_hlsl_counter offline/hlsl_counter.comp.spvasm vulkan1.1)
  assemble(uniform_id compute/uniform_id.comp.spvasm vulkan1.3)
  assemble(subgroup_vote compute/subgroup_vote.comp.spvasm vulkan1.3)
  assemble(subgroup_ballot compute/subgroup_ballot.comp.spvasm vulkan1.3)
  assemble(subgroup_integer_arithmetic compute/subgroup_integer_arithmetic.comp.spvasm vulkan1.3)
  assemble(subgroup_float_arithmetic compute/subgroup_float_arithmetic.comp.spvasm vulkan1.3)
  assemble(subgroup_compute_builtins compute/subgroup_builtins.comp.spvasm vulkan1.3)
  assemble(private_fence compute/private_fence.comp.spvasm vulkan1.3)
  assemble(vulkan_local_fence compute/vulkan_local_fence.comp.spvasm vulkan1.3)
  assemble(workgroup_fence compute/workgroup_fence.comp.spvasm vulkan1.3)
  assemble(workgroup_types compute/workgroup_types.comp.spvasm vulkan1.3)
  assemble(offline_scalar_layout offline/scalar_layout.comp.spvasm vulkan1.3)
  assemble(buffer_copy offline/buffer_copy.comp.spvasm vulkan1.3)
  assemble(offline_storage offline/storage.comp.spvasm vulkan1.3)
  assemble(offline_formatless_storage offline/formatless_storage.comp.spvasm vulkan1.1)
  assemble(offline_storage_alias offline/storage_alias.comp.spvasm vulkan1.1)
  assemble(offline_storage_cube offline/storage_cube.comp.spvasm vulkan1.1)
  assemble(offline_storage_dimensions offline/storage_dimensions.comp.spvasm vulkan1.3)
  assemble(offline_volatile_image_copy offline/volatile_image_copy.comp.spvasm vulkan1.3)
  assemble(offline_subpass offline/subpass.frag.spvasm vulkan1.3)
  assemble(offline_descriptor_image_alias offline/descriptor_alias.frag.spvasm vulkan1.3)
  assemble(offline_direct_integer_sample offline/direct_integer_sample.frag.spvasm vulkan1.1)
  assemble(offline_volatile_image_twice offline/volatile_image_twice.comp.spvasm vulkan1.3)
  assemble(offline_volatile_image_unused offline/volatile_image_unused.comp.spvasm vulkan1.3)
  assemble(offline_texel_buffer offline/texel_buffer.comp.spvasm vulkan1.3)
  assemble(offline_texel_fetch_dimensions offline/texel_fetch_dimensions.comp.spvasm vulkan1.3)
  assemble(offline_packed_texel_buffer offline/packed_texel_buffer.comp.spvasm vulkan1.3)
  assemble(offline_storage_multisample offline/storage_multisample.comp.spvasm vulkan1.1)
  assemble(offline_storage_multisample_write offline/storage_multisample_write.comp.spvasm vulkan1.1)
  assemble(offline_aggregate offline/aggregate.comp.spvasm vulkan1.3)
  assemble(offline_storage_buffer_array offline/storage_buffer_array.comp.spvasm vulkan1.3)
  assemble(offline_descriptor_alias offline/descriptor_alias.comp.spvasm vulkan1.3)
  assemble(offline_uniform_buffer_array offline/uniform_buffer_array.comp.spvasm vulkan1.3)
  assemble(offline_array_length offline/array_length.comp.spvasm vulkan1.3)
  assemble(offline_variable_pointers offline/variable_pointers.comp.spvasm vulkan1.3)
  assemble(array_length_full_slots offline/array_length_full_slots.comp.spvasm vulkan1.3)
  assemble(entry_fence compute/entry_fence.comp.spvasm vulkan1.3)
  assemble(float_preserve compute/float_preserve.comp.spvasm vulkan1.3)
  assemble(compute_float_default compute/float_math_default.comp.spvasm vulkan1.3)
  assemble(fragment_float_default frag/float_math_default.frag.spvasm vulkan1.3)
  assemble(entry_fence_device_store compute/entry_fence_device_store.comp.spvasm vulkan1.3)
  assemble(entry_fence_atomic compute/entry_fence_atomic.comp.spvasm vulkan1.3)
  assemble(shared_fence_reject compute/shared_fence_reject.comp.spvasm vulkan1.3)
  assemble(subgroup_fragment_builtins frag/subgroup_builtins.frag.spvasm vulkan1.3)
  assemble(vertex_outputs frag/vertex_outputs.vert.spvasm vulkan1.3)
  assemble(per_vertex_point_size frag/per_vertex_point_size.vert.spvasm vulkan1.3)
  assemble(draw_parameters frag/draw_parameters.vert.spvasm vulkan1.1)
  assemble(view_index frag/view_index.frag.spvasm vulkan1.1)
  assemble(sample_position frag/sample_position.frag.spvasm vulkan1.3)
  assemble(workgroup_size_literals compute/workgroup_size_literals.comp.spvasm vulkan1.3)
  assemble(local_size_id compute/local_size_id.comp.spvasm vulkan1.3)
  assemble(matrix_instructions compute/matrix_instructions.comp.spvasm vulkan1.3)
  assemble(tex3d_projected tex/tex3d_projected.frag.spvasm vulkan1.1)
  assemble(offline_dual_source offline/dual_source.frag.spvasm vulkan1.3)
  assemble(fragment_terminate frag/terminate.frag.spvasm vulkan1.1)
  assemble(fragment_atomic_exchange frag/atomic_exchange.frag.spvasm vulkan1.3)
  assemble(fragment_fwidth frag/fwidth.frag.spvasm vulkan1.3)
  assemble(fragment_derivative_controls frag/derivative_controls.frag.spvasm vulkan1.3)
  set(TEST_SPV ${ids_SPV} ${shared_SPV} ${atomics_SPV} ${fetch_SPV} ${bits_SPV} ${dispatch_SPV}
               ${quad_SPV} ${triangle_SPV} ${cull_SPV} ${sample_SPV} ${demote_SPV} ${fma_SPV}
               ${layer2da_SPV} ${tex2d_SPV} ${cube_SPV} ${cubearray_SPV} ${tex3d_SPV} ${layer2dagrad_SPV} ${cubegrad_SPV} ${tex3dgrad_SPV} ${mathieee_SPV} ${lodbias_SPV}
               ${flat_vert_SPV} ${flat_frag_SPV} ${narrow_SPV} ${strict_math_SPV} ${strict_fma_SPV})
  add_custom_target(test_data ALL DEPENDS ${grouped_half_rounding_SPV} ${fragment_terminate_SPV}
                                   ${fragment_atomic_exchange_SPV} ${fragment_fwidth_SPV} ${fragment_derivative_controls_SPV} ${local_copy_alignment_SPV} ${local_copy_bool_vector_SPV} ${feedback_SPV} ${TEST_SPV} ${intnoflat_SPV} ${ieee_SPV} ${pack_SPV} ${half_constants_SPV} ${half_arithmetic_SPV} ${half_fsign_reject_SPV} ${replicated_composites_SPV} ${strictmul_SPV} ${strictmul_none_SPV} ${integer_SPV} ${float_math_SPV} ${packing_SPV}
                                   ${glslext_comp_SPV} ${glslext_frag_SPV} ${atomic_extra_SPV} ${fetchstate_SPV} ${tilecull_SPV} ${barycentric_SPV} ${ordered_SPV} ${interpolate_SPV}
                                   ${rastercentroid_SPV} ${uniform_id_SPV} ${subgroup_vote_SPV} ${subgroup_ballot_SPV}
                                   ${subgroup_integer_arithmetic_SPV} ${subgroup_float_arithmetic_SPV}
                                   ${subgroup_compute_builtins_SPV} ${subgroup_fragment_builtins_SPV}
                                   ${private_fence_SPV} ${workgroup_fence_SPV} ${workgroup_types_SPV} ${buffer_copy_SPV} ${offline_storage_SPV} ${offline_storage_alias_SPV} ${offline_storage_cube_SPV} ${offline_storage_dimensions_SPV} ${offline_volatile_image_copy_SPV} ${offline_volatile_image_twice_SPV} ${offline_volatile_image_unused_SPV} ${offline_subpass_SPV} ${offline_descriptor_image_alias_SPV} ${offline_direct_integer_sample_SPV} ${offline_texel_fetch_dimensions_SPV} ${offline_packed_texel_buffer_SPV} ${offline_texel_buffer_SPV} ${offline_formatless_storage_SPV} ${offline_storage_multisample_SPV} ${offline_storage_multisample_write_SPV} ${offline_scalar_layout_SPV} ${offline_aggregate_SPV} ${shared_fence_reject_SPV}
                                   ${offline_storage_buffer_array_SPV} ${offline_descriptor_alias_SPV} ${offline_uniform_buffer_array_SPV} ${offline_array_length_SPV} ${offline_variable_pointers_SPV} ${array_length_full_slots_SPV} ${vulkan_local_fence_SPV}
                                   ${entry_fence_SPV} ${entry_fence_device_store_SPV} ${entry_fence_atomic_SPV}
                                   ${float_preserve_SPV} ${compute_float_default_SPV} ${fragment_float_default_SPV}
                                   ${vertex_outputs_SPV} ${per_vertex_point_size_SPV}
                                   ${draw_parameters_SPV} ${view_index_SPV} ${sample_position_SPV}
                                   ${workgroup_size_literals_SPV} ${local_size_id_SPV}
                                   ${matrix_instructions_SPV} ${tex3d_projected_SPV}
                                   ${offline_dual_source_SPV}
                                   ${tables_SPV} ${dropped_SPV} ${guard_frag_SPV} ${guard_vert_SPV} ${guard_comp_SPV}
                                   ${forward_vert_SPV} ${lanes_SPV} ${keepbranch_SPV}
                                   ${image_write_SPV} ${direct_stencil_SPV} ${direct_half_SPV} ${offline_expect_assume_SPV} ${offline_local_copy_SPV} ${offline_intel_integer_SPV} ${offline_device_index_SPV} ${offline_hlsl_counter_SPV})
  add_executable(cpu_tests tests/cpu_tests.cpp)
  target_include_directories(cpu_tests PRIVATE "${SPIRV2AIR_SPIRV_HEADERS_DIR}")
  target_link_libraries(cpu_tests PRIVATE spirv2air airkit)
  add_dependencies(cpu_tests test_data)
  add_test(NAME cpu_tests COMMAND cpu_tests ${TEST_SPV} ${intnoflat_SPV} ${grouped_half_rounding_SPV} ${offline_device_index_SPV})
  add_test(NAME cpu_texel_fetch_1d_lod COMMAND cpu_tests --texel-fetch-1d-lod ${offline_texel_fetch_dimensions_SPV})
  set_tests_properties(cpu_tests cpu_texel_fetch_1d_lod PROPERTIES LABELS CPU)
  add_executable(feedback_cpu tests/feedback_cpu.cpp)
  target_link_libraries(feedback_cpu PRIVATE spirv2air)
  add_dependencies(feedback_cpu test_data)
  add_test(NAME feedback_cpu COMMAND feedback_cpu ${feedback_SPV})
  set_tests_properties(feedback_cpu PROPERTIES LABELS CPU)
  add_executable(barycentric_cpu tests/barycentric_cpu.cpp)
  target_link_libraries(barycentric_cpu PRIVATE spirv2air airkit)
  add_dependencies(barycentric_cpu test_data)
  add_test(NAME barycentric_cpu COMMAND barycentric_cpu ${barycentric_SPV})
  set_tests_properties(barycentric_cpu PROPERTIES LABELS CPU)
  add_executable(interpolate_cpu tests/interpolate_cpu.cpp)
  target_link_libraries(interpolate_cpu PRIVATE spirv2air)
  add_dependencies(interpolate_cpu test_data)
  add_test(NAME interpolate_cpu COMMAND interpolate_cpu ${interpolate_SPV} ${rastercentroid_SPV})
  set_tests_properties(interpolate_cpu PROPERTIES LABELS CPU)
  add_executable(ordered_cpu tests/ordered_cpu.cpp)
  target_link_libraries(ordered_cpu PRIVATE spirv2air airkit)
  add_dependencies(ordered_cpu test_data)
  add_test(NAME ordered_cpu COMMAND ordered_cpu ${ordered_SPV})
  set_tests_properties(ordered_cpu PROPERTIES LABELS CPU)
  add_executable(dropped_cpu tests/dropped_cpu.cpp)
  target_link_libraries(dropped_cpu PRIVATE spirv2air)
  add_dependencies(dropped_cpu test_data)
  add_test(NAME dropped_cpu COMMAND dropped_cpu ${dropped_SPV})
  set_tests_properties(dropped_cpu PROPERTIES LABELS CPU)
  add_executable(half_packing_cpu tests/half_packing_cpu.cpp)
  target_link_libraries(half_packing_cpu PRIVATE spirv2air)
  add_dependencies(half_packing_cpu test_data)
  add_test(NAME half_packing_cpu COMMAND half_packing_cpu ${pack_SPV})
  set_tests_properties(half_packing_cpu PROPERTIES LABELS CPU)
  add_executable(fold_cpu tests/fold_cpu.cpp)
  target_link_libraries(fold_cpu PRIVATE spirv2air airkit)
  add_test(NAME fold_cpu COMMAND fold_cpu)
  set_tests_properties(fold_cpu PROPERTIES LABELS CPU)
  add_executable(forward_cpu tests/forward_cpu.cpp)
  target_link_libraries(forward_cpu PRIVATE spirv2air airkit)
  add_test(NAME forward_cpu COMMAND forward_cpu)
  set_tests_properties(forward_cpu PROPERTIES LABELS CPU)
  add_executable(keepbranch_cpu tests/keepbranch_cpu.cpp)
  target_link_libraries(keepbranch_cpu PRIVATE spirv2air airkit)
  add_dependencies(keepbranch_cpu test_data)
  add_test(NAME keepbranch_cpu COMMAND keepbranch_cpu ${keepbranch_SPV})
  set_tests_properties(keepbranch_cpu PROPERTIES LABELS CPU)
  add_executable(container_cpu tests/container_cpu.cpp)
  target_link_libraries(container_cpu PRIVATE airkit)
  add_test(NAME container_cpu COMMAND container_cpu)
  set_tests_properties(container_cpu PROPERTIES LABELS CPU)
  if(SPIRV2AIR_BUILD_CLI)
    add_test(NAME cli_translate COMMAND spirv2air_cli ${ids_SPV} ${CMAKE_CURRENT_BINARY_DIR}/cli-output.metallib --buffer 0:0:0)
    set_tests_properties(cli_translate PROPERTIES LABELS CPU)
    add_test(NAME cli_missing_input COMMAND spirv2air_cli missing-input.spv ${CMAKE_CURRENT_BINARY_DIR}/missing.metallib)
    add_test(NAME cli_invalid_option COMMAND spirv2air_cli ignored.spv ignored.metallib --buffer invalid)
    set_tests_properties(cli_missing_input cli_invalid_option PROPERTIES LABELS CPU WILL_FAIL TRUE)
    add_test(NAME cli_half_rtz COMMAND spirv2air_cli ${pack_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/half-rtz-output.metallib --buffer 0:0:0 --buffer 0:1:1 --half-packing-rounding rtz)
    add_test(NAME cli_half_invalid COMMAND spirv2air_cli ${pack_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/half-invalid.metallib --half-packing-rounding invalid)
    set_tests_properties(cli_half_rtz PROPERTIES LABELS CPU)
    set_tests_properties(cli_half_invalid PROPERTIES LABELS CPU WILL_FAIL TRUE)
    add_test(NAME cpu_ieee_translate COMMAND spirv2air_cli ${ieee_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/ieee-output.metallib --buffer 0:0:0 --buffer 0:1:1)
    set_tests_properties(cpu_ieee_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_intel_integer_translate COMMAND spirv2air_cli ${offline_intel_integer_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/intel-integer.metallib --buffer 0:0:0 --buffer 0:1:1)
    set_tests_properties(cpu_intel_integer_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_expect_assume_translate COMMAND spirv2air_cli ${offline_expect_assume_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/expect-assume.metallib --buffer 0:0:0)
    set_tests_properties(cpu_expect_assume_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_local_copy_translate COMMAND spirv2air_cli ${offline_local_copy_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/local-copy.metallib --buffer 0:0:0)
    set_tests_properties(cpu_local_copy_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_fragment_terminate COMMAND spirv2air_cli ${fragment_terminate_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/fragment-terminate.metallib)
    set_tests_properties(cpu_fragment_terminate PROPERTIES LABELS CPU)
    add_test(NAME cpu_fragment_atomic_exchange COMMAND spirv2air_cli ${fragment_atomic_exchange_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/fragment-atomic-exchange.metallib --direct-bindings --buffer 0:0:0)
    set_tests_properties(cpu_fragment_atomic_exchange PROPERTIES LABELS CPU)
    add_test(NAME cpu_fragment_fwidth COMMAND spirv2air_cli ${fragment_fwidth_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/fragment-fwidth.metallib --direct-bindings)
    set_tests_properties(cpu_fragment_fwidth PROPERTIES LABELS CPU)
    add_test(NAME cpu_fragment_derivative_controls COMMAND spirv2air_cli ${fragment_derivative_controls_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/fragment-derivative-controls.metallib --direct-bindings)
    set_tests_properties(cpu_fragment_derivative_controls PROPERTIES LABELS CPU)
    add_test(NAME cpu_replicated_composites COMMAND spirv2air_cli ${replicated_composites_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/replicated-composites.metallib --buffer 0:0:0)
    set_tests_properties(cpu_replicated_composites PROPERTIES LABELS CPU)
    add_test(NAME cpu_device_index_cli COMMAND spirv2air_cli ${offline_device_index_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/device-index.metallib --buffer 0:0:0)
    set_tests_properties(cpu_device_index_cli PROPERTIES LABELS CPU)
    add_test(NAME cpu_hlsl_counter_translate COMMAND spirv2air_cli ${offline_hlsl_counter_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/hlsl-counter.metallib --buffer 0:0:4 --buffer 0:1:7)
    set_tests_properties(cpu_hlsl_counter_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_uniform_id_translate COMMAND spirv2air_cli ${uniform_id_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/uniform-id.metallib --buffer 0:0:0)
    set_tests_properties(cpu_uniform_id_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_subgroup_vote_translate COMMAND spirv2air_cli ${subgroup_vote_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/subgroup-vote.metallib --buffer 0:0:0)
    set_tests_properties(cpu_subgroup_vote_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_subgroup_ballot_translate COMMAND spirv2air_cli ${subgroup_ballot_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/subgroup-ballot.metallib --buffer 0:0:0)
    set_tests_properties(cpu_subgroup_ballot_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_subgroup_integer_arithmetic_translate COMMAND spirv2air_cli ${subgroup_integer_arithmetic_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/subgroup-integer-arithmetic.metallib --buffer 0:0:0)
    set_tests_properties(cpu_subgroup_integer_arithmetic_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_subgroup_float_arithmetic_translate COMMAND spirv2air_cli ${subgroup_float_arithmetic_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/subgroup_float_arithmetic.metallib --buffer 0:0:0)
    set_tests_properties(cpu_subgroup_float_arithmetic_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_matrix_instructions_translate COMMAND spirv2air_cli ${matrix_instructions_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/matrix_instructions.metallib --buffer 0:0:0)
    set_tests_properties(cpu_matrix_instructions_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_tex3d_projected_translate COMMAND spirv2air_cli ${tex3d_projected_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/tex3d_projected.metallib)
    set_tests_properties(cpu_tex3d_projected_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_dual_source_translate COMMAND spirv2air_cli ${offline_dual_source_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/dual-source.metallib --direct-bindings)
    set_tests_properties(cpu_dual_source_translate PROPERTIES LABELS CPU)
    add_test(NAME cpu_vertex_outputs COMMAND spirv2air_cli ${vertex_outputs_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/vertex-outputs.metallib)
    add_test(NAME cpu_per_vertex_point_size COMMAND spirv2air_cli ${per_vertex_point_size_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/per-vertex-point-size.metallib)
    set_tests_properties(cpu_vertex_outputs cpu_per_vertex_point_size PROPERTIES LABELS CPU)
    add_test(NAME cpu_private_fence COMMAND spirv2air_cli ${private_fence_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/private-fence.metallib)
    add_test(NAME cpu_vulkan_local_fence COMMAND spirv2air_cli ${vulkan_local_fence_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/vulkan-local-fence.metallib)
    set_tests_properties(cpu_vulkan_local_fence PROPERTIES LABELS CPU)
    add_test(NAME cpu_workgroup_types COMMAND spirv2air_cli ${workgroup_types_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/workgroup-types.metallib --buffer 0:0:0)
    set_tests_properties(cpu_workgroup_types PROPERTIES LABELS CPU)
    add_test(NAME cpu_buffer_aggregate COMMAND spirv2air_cli ${offline_aggregate_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/buffer-aggregate.metallib --buffer 0:6:3)
    add_test(NAME cpu_buffer_scalar_layout COMMAND spirv2air_cli ${offline_scalar_layout_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/buffer-scalar-layout.metallib --buffer 0:2:5 --buffer 0:6:3)
    set_tests_properties(cpu_buffer_aggregate cpu_buffer_scalar_layout PROPERTIES LABELS CPU)
    add_test(NAME cpu_buffer_copy COMMAND spirv2air_cli ${buffer_copy_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/buffer-copy.metallib --buffer 0:2:4)
    set_tests_properties(cpu_buffer_copy PROPERTIES LABELS CPU)
    add_test(NAME cpu_variable_pointers COMMAND spirv2air_cli ${offline_variable_pointers_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/variable-pointers.metallib --buffer 0:0:0 --buffer 0:1:1 --buffer 0:2:2)
    set_tests_properties(cpu_variable_pointers PROPERTIES LABELS CPU)
    add_test(NAME cpu_storage_textures COMMAND spirv2air_cli ${offline_storage_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/storage-textures.metallib --texture 0:2:4 --texture 1:3:1 --texture 0:9:5)
    add_test(NAME cpu_formatless_storage COMMAND spirv2air_cli ${offline_formatless_storage_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/formatless-storage.metallib --texture 0:0:0 --texture 0:1:1)
    add_test(NAME cpu_reject_multisampled_storage_write COMMAND ${CMAKE_COMMAND}
      -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_storage_multisample_write_SPV}
      "-DARGS=--texture;0:0:0" "-DREJECT_MESSAGE=multisampled storage image writes are unsupported"
      -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/reject-multisampled-storage-write
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
    set_tests_properties(cpu_storage_textures cpu_formatless_storage cpu_reject_multisampled_storage_write PROPERTIES LABELS CPU)
    add_test(NAME cpu_storage_alias COMMAND spirv2air_cli ${offline_storage_alias_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/storage-alias.metallib --texture 0:0:0 --texture 0:1:1)
    add_test(NAME cpu_reject_storage_texture_slot_collision COMMAND ${CMAKE_COMMAND}
      -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_storage_alias_SPV}
      "-DARGS=--texture;0:0:0;--texture;0:1:0" "-DREJECT_MESSAGE=incompatible descriptors share a Metal texture slot"
      -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/reject-storage-texture-slot-collision
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
    set_tests_properties(cpu_storage_alias cpu_reject_storage_texture_slot_collision PROPERTIES LABELS CPU)
    add_test(NAME cpu_reject_packed_texel_buffer_size COMMAND ${CMAKE_COMMAND}
      -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_texel_buffer_SPV}
      "-DARGS=--texture;0:3:0;--texture;0:7:1;--texture;0:9:2;--texture;0:11:3"
      "-DREJECT_MESSAGE=packed texel buffers cannot report their logical length"
      -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/reject-packed-texel-buffer-size
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
    set_tests_properties(cpu_reject_packed_texel_buffer_size PROPERTIES LABELS CPU)
    add_test(NAME cpu_volatile_image_copy COMMAND spirv2air_cli ${offline_volatile_image_copy_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/volatile-image-copy.metallib --buffer 0:0:0 --texture 0:1:3)
    add_test(NAME cpu_input_attachment COMMAND spirv2air_cli ${offline_subpass_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/input-attachment.metallib
      --direct-bindings --texture 0:3:0 --texture 0:7:1)
    add_test(NAME cpu_direct_integer_sample COMMAND spirv2air_cli ${offline_direct_integer_sample_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/direct-integer-sample.metallib --direct-bindings
      --texture 0:0:0 --texture 0:1:1 --sampler 0:2:2)
    set_tests_properties(cpu_volatile_image_copy cpu_input_attachment cpu_direct_integer_sample PROPERTIES LABELS CPU)
    foreach(case IN ITEMS twice unused)
      add_test(NAME cpu_reject_volatile_image_${case} COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_volatile_image_${case}_SPV}
        "-DARGS=--buffer;0:0:0;--texture;0:1:3"
        "-DREJECT_MESSAGE=Volatile requires one observable storage image read"
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/reject-volatile-image-${case}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(cpu_reject_volatile_image_${case} PROPERTIES LABELS CPU)
    endforeach()
    add_test(NAME cpu_storage_buffer_array COMMAND spirv2air_cli ${offline_storage_buffer_array_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/storage-buffer-array.metallib --buffer 1:2:4)
    add_test(NAME cpu_uniform_buffer_array COMMAND spirv2air_cli ${offline_uniform_buffer_array_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/uniform-buffer-array.metallib --buffer 1:2:4 --buffer 1:3:6 --buffer 1:4:7)
    add_test(NAME cpu_descriptor_alias COMMAND spirv2air_cli ${offline_descriptor_alias_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/descriptor-alias.metallib --buffer 0:2:4)
    add_test(NAME cpu_reject_buffer_slot_overflow COMMAND ${CMAKE_COMMAND}
      -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_storage_buffer_array_SPV}
      "-DARGS=--buffer;1:2:29" "-DREJECT_MESSAGE=buffer binding exceeds Metal buffer slots"
      -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/reject-buffer-slot-overflow
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
    add_test(NAME cpu_reject_buffer_slot_overlap COMMAND ${CMAKE_COMMAND}
      -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_uniform_buffer_array_SPV}
      "-DARGS=--buffer;1:2:4;--buffer;1:3:5;--buffer;1:4:7" "-DREJECT_MESSAGE=share a Metal buffer slot"
      -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/reject-buffer-slot-overlap
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
    set_tests_properties(cpu_storage_buffer_array cpu_uniform_buffer_array cpu_descriptor_alias
      cpu_reject_buffer_slot_overflow cpu_reject_buffer_slot_overlap PROPERTIES LABELS CPU)
    add_test(NAME cpu_array_length COMMAND spirv2air_cli ${offline_array_length_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/array-length.metallib --buffer 0:1:2 --buffer 0:3:4)
    set_tests_properties(cpu_array_length PROPERTIES LABELS CPU
      PASS_REGULAR_EXPRESSION "Buffer size table uses Metal slot 0")
    add_test(NAME cpu_array_length_dense_slots COMMAND spirv2air_cli ${offline_array_length_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/array-length-dense.metallib --buffer 0:1:0 --buffer 0:3:2)
    set_tests_properties(cpu_array_length_dense_slots PROPERTIES LABELS CPU
      PASS_REGULAR_EXPRESSION "Buffer size table uses Metal slot 3")
    add_test(NAME cpu_reject_array_length_full_slots COMMAND ${CMAKE_COMMAND}
      -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${array_length_full_slots_SPV}
      "-DARGS=--buffer;0:0:0" "-DREJECT_MESSAGE=OpArrayLength requires a free Metal buffer slot"
      -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/reject-array-length-full-slots
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
    set_tests_properties(cpu_reject_array_length_full_slots PROPERTIES LABELS CPU)
    add_test(NAME cpu_workgroup_fence COMMAND spirv2air_cli ${workgroup_fence_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/workgroup-fence.metallib --buffer 0:0:0)
    add_test(NAME cpu_reject_shared_fence COMMAND ${CMAKE_COMMAND}
      -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${shared_fence_reject_SPV} -DARGS=
      "-DREJECT_MESSAGE=memory barrier requires Metal 3.2 atomic fences"
      -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/reject-shared-fence
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
    set_tests_properties(cpu_private_fence cpu_workgroup_fence cpu_reject_shared_fence PROPERTIES LABELS CPU)
    add_test(NAME cpu_entry_fence COMMAND spirv2air_cli ${entry_fence_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/entry-fence.metallib --buffer 0:0:0)
    set_tests_properties(cpu_entry_fence PROPERTIES LABELS CPU)
    add_test(NAME cpu_float_preserve COMMAND spirv2air_cli ${float_preserve_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/float-preserve.metallib --buffer 0:0:0)
    add_test(NAME cpu_compute_float_default COMMAND spirv2air_cli ${compute_float_default_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/compute-float-default.metallib --buffer 0:0:0)
    add_test(NAME cpu_fragment_float_default COMMAND spirv2air_cli ${fragment_float_default_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/fragment-float-default.metallib)
    set_tests_properties(cpu_float_preserve cpu_compute_float_default cpu_fragment_float_default PROPERTIES LABELS CPU)
    add_test(NAME cpu_reject_half_fsign COMMAND ${CMAKE_COMMAND}
      -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${half_fsign_reject_SPV}
      "-DARGS=--buffer;0:0:0" "-DREJECT_MESSAGE=non-32-bit FSign"
      -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/reject-half-fsign
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
    set_tests_properties(cpu_reject_half_fsign PROPERTIES LABELS CPU)
    foreach(fixture IN ITEMS entry_fence_device_store entry_fence_atomic)
      add_test(NAME cpu_reject_${fixture} COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${${fixture}_SPV}
        "-DARGS=--buffer;0:0:0"
        "-DREJECT_MESSAGE=memory barrier requires Metal 3.2 atomic fences"
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/reject-${fixture}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(cpu_reject_${fixture} PROPERTIES LABELS CPU)
    endforeach()
    add_test(NAME cpu_subgroup_compute_builtins COMMAND spirv2air_cli ${subgroup_compute_builtins_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/subgroup-compute-builtins.metallib --buffer 0:0:0)
    add_test(NAME cpu_subgroup_fragment_builtins COMMAND spirv2air_cli ${subgroup_fragment_builtins_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/subgroup-fragment-builtins.metallib)
    set_tests_properties(cpu_subgroup_compute_builtins cpu_subgroup_fragment_builtins PROPERTIES LABELS CPU)
    add_test(NAME cpu_draw_parameters_builtins COMMAND spirv2air_cli ${draw_parameters_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/draw_parameters.metallib)
    set_tests_properties(cpu_draw_parameters_builtins PROPERTIES LABELS CPU)
    add_test(NAME cpu_view_index_builtins COMMAND spirv2air_cli ${view_index_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/view_index.metallib)
    set_tests_properties(cpu_view_index_builtins PROPERTIES LABELS CPU)
    add_test(NAME cpu_sample_position_builtins COMMAND spirv2air_cli ${sample_position_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/sample_position.metallib)
    set_tests_properties(cpu_sample_position_builtins PROPERTIES LABELS CPU)
    add_test(NAME cpu_workgroup_size_literals_builtins COMMAND spirv2air_cli ${workgroup_size_literals_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/workgroup_size_literals.metallib)
    set_tests_properties(cpu_workgroup_size_literals_builtins PROPERTIES LABELS CPU)
    add_test(NAME cpu_local_size_id_builtins COMMAND spirv2air_cli ${local_size_id_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/local_size_id.metallib)
    set_tests_properties(cpu_local_size_id_builtins PROPERTIES LABELS CPU)
    if(SPIRV2AIR_ENABLE_DIAGNOSTICS)
      add_test(NAME cpu_dump_roundtrip COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${dispatch_SPV}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/dump-check
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/dump_cpu.cmake)
      set_tests_properties(cpu_dump_roundtrip PROPERTIES LABELS CPU)
    endif()
    # Optional: Apple's public validator and disassembler from the Metal toolchain accept the iOS libraries.
    execute_process(COMMAND xcrun -sdk iphoneos --find metal-validate OUTPUT_VARIABLE s2a_validate
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE s2a_validate_result)
    execute_process(COMMAND xcrun -sdk iphoneos --find metal-objdump OUTPUT_VARIABLE s2a_objdump
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE s2a_objdump_result)
    if(s2a_validate_result EQUAL 0 AND s2a_objdump_result EQUAL 0)
      add_test(NAME apple_tools_volatile_aggregate COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_aggregate_SPV}
        "-DARGS=--buffer;0:6:3"
        "-DEXPECT=store volatile float.*store volatile i32.*store volatile float.*load volatile float.*load volatile i32"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-volatile-aggregate
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      add_test(NAME apple_tools_volatile_strided COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_scalar_layout_SPV}
        "-DARGS=--buffer;0:2:5;--buffer;0:6:3"
        "-DEXPECT=load volatile float.*store volatile float"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-volatile-strided
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_volatile_aggregate apple_tools_volatile_strided PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_buffer_copy COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${buffer_copy_SPV}
        "-DARGS=--buffer;0:2:4" "-DEXPECT=store volatile i32.*load volatile i32"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-buffer-copy
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_buffer_copy PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_variable_pointers COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_variable_pointers_SPV}
        "-DARGS=--buffer;0:0:0;--buffer;0:1:1;--buffer;0:2:2"
        "-DEXPECT=ptrtoint.*icmp eq|icmp eq.*ptrtoint"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-variable-pointers
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_variable_pointers PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_storage_texture_access COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_formatless_storage_SPV}
        "-DARGS=--texture;0:0:0;--texture;0:1:1"
        "-DEXPECT=air.write_texture_2d.*air.fence_texture_2d.*air.read_texture_2d"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-storage-texture-access
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      add_test(NAME apple_tools_storage_multisample COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_storage_multisample_SPV}
        "-DARGS=--texture;0:0:0;--buffer;0:1:0;--texture;0:2:1"
        "-DEXPECT=air.read_texture_2d_ms.*air.get_num_samples_texture_2d_ms|air.get_num_samples_texture_2d_ms.*air.read_texture_2d_ms"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-storage-multisample
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_storage_texture_access apple_tools_storage_multisample PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_storage_alias COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_storage_alias_SPV}
        "-DARGS=--texture;0:0:0;--texture;0:1:1"
        "-DEXPECT=air.write_texture_2d.*air.fence_texture_2d.*air.read_texture_2d.*texture2d<float, read_write>"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-storage-alias
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_storage_alias PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_storage_cube COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_storage_cube_SPV}
        "-DARGS=--texture;0:0:0;--texture;0:1:1;--texture;0:2:2;--texture;0:3:3"
        "-DEXPECT=air.read_texture_cube_array.*air.write_texture_cube_array.*air.read_texture_cube[.].*air.write_texture_cube[.]"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-storage-cube
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      add_test(NAME apple_tools_storage_dimensions COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_storage_dimensions_SPV}
        "-DARGS=--texture;0:0:0;--texture;0:1:1;--buffer;0:2:0"
        "-DEXPECT=air.get_width_texture_1d[(][^,]*, i32 0[)].*air.get_depth_texture_3d.*air.fence_texture_1d.*air.fence_texture_3d"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-storage-dimensions
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_storage_cube apple_tools_storage_dimensions PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_texel_fetch_dimensions COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_texel_fetch_dimensions_SPV}
        "-DARGS=--texture;0:0:0;--texture;0:1:1;--texture;0:2:2;--buffer;0:3:0"
        "-DEXPECT=air.read_texture_1d.*air.read_texture_2d_array.*air.read_texture_3d"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-texel-fetch-dimensions
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_texel_fetch_dimensions PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_volatile_image_copy COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_volatile_image_copy_SPV}
        "-DARGS=--buffer;0:0:0;--texture;0:1:3"
        "-DEXPECT=call .*@air.read_texture_2d.*store i32"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-volatile-image-copy
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      add_test(NAME apple_tools_input_attachment COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_subpass_SPV}
        "-DARGS=--direct-bindings;--texture;0:3:0;--texture;0:7:1"
        "-DEXPECT=air.convert.u.v2i32.f.v2f32.*air.read_texture_2d[.]v4f32.*air.read_texture_2d_ms[.]v4f32.*air.sample_id"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-input-attachment
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      add_test(NAME apple_tools_descriptor_image_alias COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_descriptor_image_alias_SPV}
        "-DARGS=--direct-bindings;--texture;0:2:2;--sampler;0:2:3"
        "-DEXPECT=air.sample_texture_2d[.]v4f32.*air.texture.*air.sampler|air.sample_texture_2d[.]v4f32.*air.sampler.*air.texture"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-descriptor-image-alias
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      add_test(NAME apple_tools_direct_integer_sample COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_direct_integer_sample_SPV}
        "-DARGS=--direct-bindings;--texture;0:0:0;--texture;0:1:1;--sampler;0:2:2"
        "-DEXPECT=air.sample_texture_2d[.]s[.]v4i32.*air.sample_texture_2d[.]u[.]v4i32"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-direct-integer-sample
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_volatile_image_copy apple_tools_input_attachment
        apple_tools_descriptor_image_alias apple_tools_direct_integer_sample PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_packed_texel_buffer COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_packed_texel_buffer_SPV}
        "-DARGS=--texture;0:3:0;--texture;0:7:1;--texture;0:9:2;--texture;0:11:3"
        "-DEXPECT=air.read_texture_2d.*air.write_texture_2d.*air.fence_texture_2d"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-packed-texel-buffer
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_packed_texel_buffer PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_array_length COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_array_length_SPV}
        "-DARGS=--buffer;0:1:2;--buffer;0:3:4"
        "-DEXPECT=udiv i64.*air.location_index.*i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 2"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-array-length
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_array_length PROPERTIES LABELS CPU)
      foreach(fixture IN ITEMS storage_buffer_array descriptor_alias)
        if(fixture STREQUAL "storage_buffer_array")
          set(binding 1:2:4)
          set(expected "select i1.*air.location_index.*i32 4.*air.location_index.*i32 5.*air.location_index.*i32 6")
        else()
          set(binding 0:2:4)
          set(expected "air.location_index.*i32 4, i32 1, !\"air.read_write\"")
        endif()
        add_test(NAME apple_tools_${fixture} COMMAND ${CMAKE_COMMAND}
          -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${offline_${fixture}_SPV}
          "-DARGS=--buffer;${binding}" "-DEXPECT=${expected}"
          -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
          -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-${fixture}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
        set_tests_properties(apple_tools_${fixture} PROPERTIES LABELS CPU)
      endforeach()
      foreach(size_fixture IN ITEMS workgroup_size_literals local_size_id)
        if(size_fixture STREQUAL "workgroup_size_literals")
          set(expected_size 24)
        else()
          set(expected_size 30)
        endif()
        add_test(NAME apple_tools_${size_fixture} COMMAND ${CMAKE_COMMAND}
          -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${${size_fixture}_SPV} -DARGS=
          "-DEXPECT=air[.]max_work_group_size[^,]*, i32 ${expected_size}[^0-9]"
          -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
          -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-${size_fixture}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
        set_tests_properties(apple_tools_${size_fixture} PROPERTIES LABELS CPU)
      endforeach()
      add_test(NAME apple_tools_half_arithmetic COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${half_arithmetic_SPV}
        "-DEXPECT=air[.]fma[.]f16"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-half-arithmetic
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_half_arithmetic PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_half_constants COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${half_constants_SPV}
        "-DEXPECT=half 0xH3E00.*half 0xHB800.*half 0xH0001.*half 0xH8000.*half 0xH7C00.*half 0xHFC00.*half 0xH7E00.*half 0xHFE00"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-half-constants
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_half_constants PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_local_copy_alignment COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${local_copy_alignment_SPV}
        "-DEXPECT=load i1, [^\r\n]* align 1[\r\n]+[ \t]*store i1 [^\r\n]* align 1[\r\n]"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-local-copy-alignment
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_local_copy_alignment PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_ios COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${ids_SPV} -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_ios PROPERTIES LABELS CPU)
      # A module with function constants (xenia fetch state): the validator and disassembler accept them on every target.
      add_test(NAME apple_tools_fc COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${fetchstate_SPV} "-DARGS=--function-constant-set;9"
        "-DEXPECT=!air.function_constants = " -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-fc
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_fc PROPERTIES LABELS CPU)
      # Pull-model interpolation: the interpolant arguments and calls as Apple's compiler writes them for MSL.
      add_test(NAME apple_tools_interpolate COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${interpolate_SPV} -DARGS=
        "-DEXPECT=declare <4 x float> @air.interpolate_offset_perspective.v4f32\\(%struct._interpolant_t addrspace\\(1\\)\\*, <2 x float>\\)"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-interpolate
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_interpolate PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_direct_write COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${image_write_SPV}
        "-DARGS=--texture;0:0:0;--texture;0:1:1;--texture;0:2:2"
        "-DEXPECT=@air.write_texture_2d_array.u.v4i32"
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-direct-write
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_direct_write PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_direct_stencil COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${direct_stencil_SPV}
        "-DARGS=--direct-bindings;--push-constant;0;--buffer;0:0:1;--texture;1:0:2"
        "-DEXPECT=!\"air.stencil\""
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-direct-stencil
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_direct_stencil PROPERTIES LABELS CPU)
      add_test(NAME apple_tools_direct_half COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:spirv2air_cli> -DINPUT=${direct_half_SPV}
        "-DARGS=--direct-bindings;--push-constant;0"
        "-DEXPECT=!\"half4\""
        -DVALIDATE=${s2a_validate} -DOBJDUMP=${s2a_objdump}
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/apple-tools-direct-half
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/apple_validate.cmake)
      set_tests_properties(apple_tools_direct_half PROPERTIES LABELS CPU)
    endif()
    add_test(NAME cpu_strictmul_none COMMAND spirv2air_cli ${strictmul_none_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/strictmul-none.metallib --buffer 0:0:0 --buffer 0:1:1)
    set_tests_properties(cpu_strictmul_none PROPERTIES LABELS CPU)
    add_test(NAME cpu_barycentric_translate COMMAND spirv2air_cli ${barycentric_SPV}
      ${CMAKE_CURRENT_BINARY_DIR}/barycentric.metallib)
    set_tests_properties(cpu_barycentric_translate PROPERTIES LABELS CPU)
    add_test(NAME cli_help COMMAND spirv2air_cli --help)
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/test-manifest.txt"
      CONTENT "fixture.vs vs default ${cull_SPV}\n")
    add_test(NAME cli_manifest COMMAND spirv2air_cli --manifest
      "${CMAKE_CURRENT_BINARY_DIR}/test-manifest.txt" "${CMAKE_CURRENT_BINARY_DIR}/batch-output")
    add_test(NAME cli_legacy_manifest COMMAND spirv2air_cli
      "${CMAKE_CURRENT_BINARY_DIR}/test-manifest.txt" "${CMAKE_CURRENT_BINARY_DIR}/legacy-batch-output")
    set_tests_properties(cli_help cli_manifest cli_legacy_manifest PROPERTIES LABELS CPU)
  endif()
  if(SPIRV2AIR_BUILD_GPU_TESTS)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 17)
    foreach(name airkit compute tess frag cull dispatch tex math fc tilecull flat barycentric ordered interpolate centroid feedback fold forward direct)
      add_executable(${name}_gpu tests/${name}_gpu.mm)
      target_link_libraries(${name}_gpu PRIVATE spirv2air airkit "-framework Metal" "-framework Foundation")
      target_compile_options(${name}_gpu PRIVATE -fobjc-arc)
      add_dependencies(${name}_gpu test_data)
    endforeach()
    add_test(NAME feedback_gpu COMMAND feedback_gpu ${feedback_SPV})
    set_tests_properties(feedback_gpu PROPERTIES LABELS GPU RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
    add_test(NAME airkit_gpu COMMAND airkit_gpu)
    add_test(NAME fold_gpu COMMAND fold_gpu)
    add_test(NAME forward_gpu COMMAND forward_gpu ${forward_vert_SPV})
    add_test(NAME compute_gpu COMMAND compute_gpu ${ids_SPV} ${shared_SPV} ${atomics_SPV} ${fetch_SPV} ${bits_SPV} ${ieee_SPV} ${pack_SPV} ${strictmul_SPV}
             ${integer_SPV} ${float_math_SPV} ${packing_SPV} ${atomic_extra_SPV} ${strictmul_none_SPV} ${tables_SPV} ${lanes_SPV} ${local_copy_bool_vector_SPV} ${half_arithmetic_SPV} ${offline_storage_alias_SPV} ${offline_storage_cube_SPV} ${offline_storage_dimensions_SPV} ${offline_packed_texel_buffer_SPV} ${offline_texel_fetch_dimensions_SPV} ${offline_volatile_image_copy_SPV} ${replicated_composites_SPV} ${offline_device_index_SPV} ${offline_hlsl_counter_SPV} ${subgroup_vote_SPV} ${subgroup_ballot_SPV}
             ${subgroup_integer_arithmetic_SPV} ${subgroup_float_arithmetic_SPV} ${matrix_instructions_SPV}
             ${subgroup_compute_builtins_SPV} ${private_fence_SPV} ${workgroup_fence_SPV} ${entry_fence_SPV} ${float_preserve_SPV} ${compute_float_default_SPV} ${workgroup_types_SPV} ${offline_aggregate_SPV} ${offline_scalar_layout_SPV} ${offline_storage_buffer_array_SPV} ${offline_descriptor_alias_SPV} ${offline_uniform_buffer_array_SPV} ${offline_array_length_SPV} ${buffer_copy_SPV} ${offline_variable_pointers_SPV} ${offline_storage_SPV} ${offline_formatless_storage_SPV})
    add_test(NAME tess_gpu COMMAND tess_gpu ${quad_SPV} ${triangle_SPV})
    add_test(NAME frag_gpu COMMAND frag_gpu ${sample_SPV} ${demote_SPV} ${fma_SPV} ${subgroup_fragment_builtins_SPV}
      ${sample_position_SPV} ${view_index_SPV} ${draw_parameters_SPV} ${offline_dual_source_SPV}
      ${vertex_outputs_SPV} ${per_vertex_point_size_SPV} ${fragment_float_default_SPV})
    add_test(NAME strict_math_gpu COMMAND frag_gpu ${sample_SPV} ${demote_SPV} ${strict_math_SPV})
    add_test(NAME strict_fma_gpu COMMAND frag_gpu ${sample_SPV} ${demote_SPV} ${strict_fma_SPV})
    add_test(NAME flat_gpu COMMAND flat_gpu ${flat_vert_SPV} ${flat_frag_SPV} ${narrow_SPV})
    add_test(NAME barycentric_gpu COMMAND barycentric_gpu ${barycentric_SPV})
    set_tests_properties(barycentric_gpu PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME interpolate_gpu COMMAND interpolate_gpu ${interpolate_SPV})
    set_tests_properties(interpolate_gpu PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME centroid_gpu COMMAND centroid_gpu ${rastercentroid_SPV})
    set_tests_properties(centroid_gpu PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME ordered_gpu COMMAND ordered_gpu ${ordered_SPV})
    set_tests_properties(ordered_gpu PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME cull_gpu COMMAND cull_gpu ${cull_SPV})
    add_test(NAME dispatch_gpu COMMAND dispatch_gpu ${dispatch_SPV})
    add_test(NAME math_gpu COMMAND math_gpu ${mathieee_SPV} ${glslext_comp_SPV} ${glslext_frag_SPV}
      ${guard_frag_SPV} ${guard_vert_SPV} ${guard_comp_SPV})
    add_test(NAME fc_gpu COMMAND fc_gpu ${fetchstate_SPV})
    add_test(NAME tilecull_gpu COMMAND tilecull_gpu ${tilecull_SPV})
    add_test(NAME tex_gpu COMMAND tex_gpu ${layer2da_SPV} ${tex2d_SPV} ${cube_SPV} ${cubearray_SPV} ${tex3d_SPV}
      ${layer2dagrad_SPV} ${cubegrad_SPV} ${tex3dgrad_SPV} ${lodbias_SPV} ${tex3d_projected_SPV})
    add_test(NAME direct_gpu COMMAND direct_gpu ${image_write_SPV} ${direct_stencil_SPV} ${direct_half_SPV}
      ${fragment_atomic_exchange_SPV} ${fragment_fwidth_SPV} ${fragment_derivative_controls_SPV})
    set_tests_properties(airkit_gpu fold_gpu forward_gpu compute_gpu tess_gpu frag_gpu strict_math_gpu strict_fma_gpu cull_gpu dispatch_gpu tex_gpu math_gpu fc_gpu tilecull_gpu flat_gpu barycentric_gpu ordered_gpu
                         interpolate_gpu centroid_gpu direct_gpu PROPERTIES LABELS GPU RUN_SERIAL TRUE)
  endif()
endif()
