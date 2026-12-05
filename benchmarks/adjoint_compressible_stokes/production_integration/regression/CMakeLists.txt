cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1.0 REQUIRED HINTS ${Aspect_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(compressible_adjoint_regression CXX)
find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
if(NOT ASPECT_BUILD_RELEASE)
  message(FATAL_ERROR "The validated compressible adjoint regression project requires a Release ASPECT build.")
endif()
set(ASPECT_BINARY "${Aspect_DIR}/aspect-release" CACHE FILEPATH "Matching Release ASPECT executable")
if(NOT EXISTS "${ASPECT_BINARY}")
  message(STATUS "Build the matching Release ASPECT executable before running CTest: ${ASPECT_BINARY}")
endif()
set(ASPECT_COMPRESSIBLE_TEST_MEMORY_MIB 2048 CACHE STRING "Maximum RSS MiB of each test process tree")
get_filename_component(INTEGRATION_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(BENCHMARK_DIR "${INTEGRATION_DIR}/.." ABSOLUTE)
# Reuse fixture sources without inheriting their standalone install paths.
# Build only matching Release plugins, even for a dual ASPECT installation.
set(ASPECT_BUILD_DEBUG OFF)
add_library(native_framework_fixture SHARED "${INTEGRATION_DIR}/framework/fixture.cc")
ASPECT_SETUP_PLUGIN(native_framework_fixture)
add_library(native_framework_quiet_failures SHARED "${INTEGRATION_DIR}/framework/quiet.cc")
ASPECT_SETUP_PLUGIN(native_framework_quiet_failures)
add_library(material_parameter_fixture SHARED "${INTEGRATION_DIR}/material_optimization/fixture.cc")
ASPECT_SETUP_PLUGIN(material_parameter_fixture)
add_library(material_transaction_audit SHARED "${INTEGRATION_DIR}/material_optimization/audit.cc")
ASPECT_SETUP_PLUGIN(material_transaction_audit)

# ASPECT_SETUP_PLUGIN uses .release targets only in dual Debug/Release builds.
function(release_plugin name output)
  if(TARGET ${name}.release)
    set(${output} "$<TARGET_FILE:${name}.release>" PARENT_SCOPE)
  else()
    set(${output} "$<TARGET_FILE:${name}>" PARENT_SCOPE)
  endif()
endfunction()
release_plugin(material_parameter_fixture MATERIAL_PLUGIN)
release_plugin(material_transaction_audit AUDIT_PLUGIN)
release_plugin(native_framework_fixture NATIVE_PLUGIN)
release_plugin(native_framework_quiet_failures QUIET_PLUGIN)
enable_testing()
function(adjoint_case name label timeout)
  math(EXPR guard_timeout "${timeout}-20")
  add_test(NAME compressible_adjoint.${name}
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/run_case.py"
      --case ${name} --aspect "${ASPECT_BINARY}" --material-plugin "${MATERIAL_PLUGIN}"
      --audit-plugin "${AUDIT_PLUGIN}" --native-plugin "${NATIVE_PLUGIN}"
      --quiet-plugin "${QUIET_PLUGIN}" --output "${CMAKE_CURRENT_BINARY_DIR}/results"
      --memory-mib "${ASPECT_COMPRESSIBLE_TEST_MEMORY_MIB}" --timeout ${guard_timeout})
  set_tests_properties(compressible_adjoint.${name} PROPERTIES
    LABELS "compressible;${label}" TIMEOUT ${timeout} PROCESSORS 1
    RESOURCE_LOCK aspect_compressible_serial
    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;PYTHONOPTIMIZE=0;PYTHONDONTWRITEBYTECODE=1")
endfunction()
adjoint_case(contracts compressible-smoke 120)
adjoint_case(smoke compressible-smoke 180)
adjoint_case(transactions compressible-smoke 180)
adjoint_case(exports compressible-smoke 180)
adjoint_case(rejections compressible-smoke 300)
adjoint_case(parameter_taylor compressible-nightly 300)
adjoint_case(inversions compressible-nightly 600)
adjoint_case(extras compressible-nightly 900)
adjoint_case(taylor compressible-nightly 1800)
