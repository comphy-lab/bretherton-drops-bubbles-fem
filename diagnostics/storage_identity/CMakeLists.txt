cmake_minimum_required(VERSION 3.26...4.2)
project(storage_identity LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python 3.13.14 EXACT COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)
foreach(required PYOOMPH_SOURCE PYOOMPH_CORE PYOOMPH_BUILD_RECEIPT
                 STORAGE_IDENTITY_NANOBIND_ROOT STORAGE_IDENTITY_NANOBIND_WHEEL)
  if(NOT DEFINED ${required} OR NOT IS_ABSOLUTE "${${required}}" OR NOT EXISTS "${${required}}")
    message(FATAL_ERROR "Existing ${required} is required")
  endif()
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/verify_build.py" "${CMAKE_CURRENT_SOURCE_DIR}/module.cpp"
  "${PYOOMPH_BUILD_RECEIPT}" "${PYOOMPH_CORE}" "${STORAGE_IDENTITY_NANOBIND_WHEEL}")
set(verify_args
  --receipt "${PYOOMPH_BUILD_RECEIPT}" --source "${PYOOMPH_SOURCE}"
  --core "${PYOOMPH_CORE}"
  --nanobind "${STORAGE_IDENTITY_NANOBIND_ROOT}"
  --wheel "${STORAGE_IDENTITY_NANOBIND_WHEEL}")
# Configure performs metadata checks only. Native certification is an
# explicit, separately admitted verify_build.py invocation after the build.
execute_process(COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/verify_build.py"
  --stage inputs ${verify_args} RESULT_VARIABLE checked OUTPUT_VARIABLE verified ERROR_VARIABLE verify_error)
if(NOT checked EQUAL 0)
  message(FATAL_ERROR "Unsupported native provenance: ${verify_error}")
endif()
foreach(key CMAKE_TOOLCHAIN_FILE CMAKE_CXX_COMPILER_LAUNCHER)
  if(DEFINED ${key} AND NOT "${${key}}" STREQUAL "")
    message(FATAL_ERROR "Toolchain overrides and compiler launchers are unsupported")
  endif()
endforeach()
get_cmake_property(cmake_variables CACHE_VARIABLES)
foreach(key IN LISTS cmake_variables)
  if(key MATCHES "^CMAKE_(MODULE|SHARED)_LINKER_FLAGS(_(DEBUG|RELEASE|MINSIZEREL|RELWITHDEBINFO))?$" AND NOT "${${key}}" STREQUAL "")
    message(FATAL_ERROR "Linker flag overrides are unsupported")
  endif()
endforeach()
string(JSON verified_core GET "${verified}" core)
string(JSON verified_commit GET "${verified}" source_commit)
string(JSON verified_core_sha GET "${verified}" core_sha256)
string(JSON verified_compiler GET "${verified}" compiler)
string(JSON verified_python GET "${verified}" python)
if(NOT Python_EXECUTABLE STREQUAL verified_python)
  message(FATAL_ERROR "Use the original environment interpreter")
endif()
set(nanobind_DIR "${STORAGE_IDENTITY_NANOBIND_ROOT}/cmake")
find_package(nanobind 2.9.2 EXACT CONFIG REQUIRED)
file(REAL_PATH "${CMAKE_CXX_COMPILER}" selected_compiler)
file(REAL_PATH "${verified_compiler}" expected_compiler)
if(NOT selected_compiler STREQUAL expected_compiler OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
   OR NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "15.2.0")
  message(FATAL_ERROR "Use the exact original GNU compiler")
endif()
if(NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR NOT CMAKE_CXX_FLAGS STREQUAL ""
   OR NOT CMAKE_CXX_FLAGS_RELEASE STREQUAL "-O3 -DNDEBUG")
  message(FATAL_ERROR "Only the original Release flags are supported")
endif()

# Use the existing type registry and core, never another core implementation.
nanobind_add_module(_pressure_storage_identity NB_DOMAIN pyoomph STABLE_ABI module.cpp)
set_target_properties(_pressure_storage_identity PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(_pressure_storage_identity BEFORE PRIVATE
  "${Python_INCLUDE_DIRS}"
  "${STORAGE_IDENTITY_NANOBIND_ROOT}/include"
  "${PYOOMPH_SOURCE}/src"
  "${PYOOMPH_SOURCE}/src/thirdparty"
  "${PYOOMPH_SOURCE}/src/thirdparty/oomph-lib/include")
target_compile_definitions(_pressure_storage_identity PRIVATE
  PYOOMPH_ENABLE_JIT_CACHE PYOOMPH_GINAC_HASH_PATCHED
  PYOOMPH_HAS_OPENMP PYOOMPH_HAS_SPECTRA PYOOMPH_HAS_TQMESH
  PYOOMPH_VERIFIED_SOURCE_COMMIT="${verified_commit}"
  PYOOMPH_VERIFIED_CORE_SHA256="${verified_core_sha}")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/module.cpp" module_source_sha)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt" cmake_source_sha)
target_compile_definitions(_pressure_storage_identity PRIVATE
  PYOOMPH_MODULE_SOURCE_SHA256="${module_source_sha}"
  PYOOMPH_CMAKE_SOURCE_SHA256="${cmake_source_sha}")
find_package(OpenMP REQUIRED COMPONENTS CXX)
add_library(observed_pyoomph_core SHARED IMPORTED)
set_target_properties(observed_pyoomph_core PROPERTIES IMPORTED_LOCATION "${verified_core}")
target_link_libraries(_pressure_storage_identity PRIVATE observed_pyoomph_core OpenMP::OpenMP_CXX)

# A successful link alone is not certification. conformance.py requires the
# hash-bound VERIFIED attestation from a fresh explicit native certification.
