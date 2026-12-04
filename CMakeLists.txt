# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# CHALPX: loop scheduling for asymmetric (big/LITTLE) multicores on HPX.
# Runtime headers in include/chalpx/, the Clang plugin in plugin/, the
# benchmark drivers in programs/ (NAS, PolyBench and LULESH in programs/suites/).
#
#   cmake -S . -B build -DCMAKE_CXX_COMPILER=<clang++> -DHPX_DIR=<prefix>/lib/cmake/HPX \
#         [-DTBB_DIR=<prefix>/lib/cmake/TBB] [-DCHALPX_OMP_PREFIX=<libomp prefix>]
#   cmake --build build -j 8
#
# Build steps, in order:
#   1. ChalpxPlugin.so   the Clang plugin, built against the SAME clang that
#                        compiles everything (Clang's CMake package next to it)
#   2. chalpx_sites.cpp  clang -fsyntax-only -fplugin=ChalpxPlugin.so on
#                        programs/kernels.cpp: one record per CHALPX_LOOP and
#                        one graph record per loop call in a CHALPX_STEP
#      apps_sites.cpp    the same for programs/apps.cpp (the three programs)
#      cases_sites.cpp   the same for tests/plugin_cases.cpp
#      graph_sites.cpp   the same for tests/graph_cases.cpp (graph verdicts)
#   3. chalpx_bench, sites_check: compiled with the records linked in (ELF sections
#      chalpx_sites, chalpx_graph); selftest: the runtime self-test (no HPX;
#      it runs the three programs through the graph runner with their records)
# Without clang (or with -DCHALPX_PLUGIN=OFF) steps 1-2 are skipped and the
# programs have no records: learn-kind is then skipped, everything else runs.
cmake_minimum_required(VERSION 3.20)
project(chalpx CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# Both Spark core designs run the same instructions, so -mcpu=native on
# either one gives a binary for both.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  add_compile_options(-mcpu=native)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND CHALPX_NATIVE)
  # run-x86.sh: built on the node it runs on, for that node's vector units
  add_compile_options(-march=native)
endif()

option(CHALPX_NATIVE "x86: compile with -march=native (the build node = the run node)" OFF)
option(CHALPX_PLUGIN "build the CHALPX Clang plugin and put its loop records in the programs" ON)
set(CHALPX_PLUGIN_CXX_STANDARD 17 CACHE STRING "C++ standard for the plugin (what your LLVM's headers need)")

find_package(Threads REQUIRED)
find_package(HPX REQUIRED)
if(TARGET Hwloc::hwloc)
  set(HWLOC_LIB Hwloc::hwloc)
else()
  find_library(HWLOC_LIB hwloc REQUIRED)
endif()

# ---------------------------------------------------------------- 1. plugin
set(CHALPX_HAVE_PLUGIN OFF)
if(CHALPX_PLUGIN AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  # the compiler's own install: <prefix>/bin/clang++ -> <prefix>/lib/cmake/clang
  get_filename_component(_cxx_real "${CMAKE_CXX_COMPILER}" REALPATH)
  get_filename_component(_prefix "${_cxx_real}" DIRECTORY)
  get_filename_component(_prefix "${_prefix}" DIRECTORY)
  find_package(Clang CONFIG
    HINTS "${_prefix}/lib/cmake/clang" "${_prefix}/lib64/cmake/clang" "${Clang_DIR}")
  if(Clang_FOUND)
    string(REGEX MATCH "^[0-9]+" _cxx_major "${CMAKE_CXX_COMPILER_VERSION}")
    if(NOT LLVM_VERSION_MAJOR STREQUAL _cxx_major)
      message(WARNING "CHALPX plugin: Clang package is LLVM ${LLVM_PACKAGE_VERSION} but the compiler is "
                      "${CMAKE_CXX_COMPILER_VERSION}; a plugin only loads into the clang it was built for. "
                      "Set -DClang_DIR=<that clang's prefix>/lib/cmake/clang. Building without the plugin.")
    else()
      set(CHALPX_HAVE_PLUGIN ON)
    endif()
  else()
    message(WARNING "CHALPX plugin: no Clang CMake package next to ${CMAKE_CXX_COMPILER} "
                    "(looked in ${_prefix}/lib/cmake/clang). Building without the plugin.")
  endif()
elseif(CHALPX_PLUGIN)
  message(WARNING "CHALPX plugin: the compiler is ${CMAKE_CXX_COMPILER_ID}, not Clang. Building without the plugin.")
endif()

if(CHALPX_HAVE_PLUGIN)
  message(STATUS "CHALPX plugin: ON (Clang ${LLVM_PACKAGE_VERSION} at ${_prefix})")
  add_library(ChalpxPlugin MODULE plugin/ChalpxPlugin.cpp)
  set_target_properties(ChalpxPlugin PROPERTIES PREFIX "" CXX_STANDARD ${CHALPX_PLUGIN_CXX_STANDARD}
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  target_include_directories(ChalpxPlugin SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
  separate_arguments(_llvm_defs NATIVE_COMMAND "${LLVM_DEFINITIONS}")
  target_compile_definitions(ChalpxPlugin PRIVATE ${_llvm_defs})
  if(NOT LLVM_ENABLE_RTTI)
    target_compile_options(ChalpxPlugin PRIVATE -fno-rtti)
  endif()
  # the plugin's symbols come from the clang process that loads it
  if(APPLE)
    target_link_options(ChalpxPlugin PRIVATE -undefined dynamic_lookup)
  endif()

  # ------------------------------------------------------ 2. the records
  function(chalpx_records out src)
    add_custom_command(OUTPUT ${out}
      COMMAND ${CMAKE_CXX_COMPILER} -std=c++20 -fsyntax-only
              -I${CMAKE_SOURCE_DIR}/include -I${CMAKE_SOURCE_DIR}/programs
              -fplugin=$<TARGET_FILE:ChalpxPlugin> -fplugin-arg-chalpx-out=${out} ${src}
      DEPENDS ChalpxPlugin ${src} ${CMAKE_SOURCE_DIR}/programs/kernels.hpp
              ${CMAKE_SOURCE_DIR}/include/chalpx/sites.hpp
              ${CMAKE_SOURCE_DIR}/include/chalpx/steps.hpp
              ${CMAKE_SOURCE_DIR}/programs/apps.hpp
              ${CMAKE_SOURCE_DIR}/programs/suites/suites.hpp
              ${CMAKE_SOURCE_DIR}/plugin/LoopAnalyzer.h ${CMAKE_SOURCE_DIR}/plugin/GraphAnalyzer.h
      COMMENT "CHALPX plugin: analyzing ${src}" VERBATIM)
  endfunction()
  chalpx_records(${CMAKE_BINARY_DIR}/chalpx_sites.cpp ${CMAKE_SOURCE_DIR}/programs/kernels.cpp)
  chalpx_records(${CMAKE_BINARY_DIR}/cases_sites.cpp ${CMAKE_SOURCE_DIR}/tests/plugin_cases.cpp)
  chalpx_records(${CMAKE_BINARY_DIR}/apps_sites.cpp ${CMAKE_SOURCE_DIR}/programs/apps.cpp)
  chalpx_records(${CMAKE_BINARY_DIR}/graph_sites.cpp ${CMAKE_SOURCE_DIR}/tests/graph_cases.cpp)
  set(SITES ${CMAKE_BINARY_DIR}/chalpx_sites.cpp ${CMAKE_BINARY_DIR}/apps_sites.cpp)
  set(APPS_SITES ${CMAKE_BINARY_DIR}/apps_sites.cpp)
  set(CASES ${CMAKE_BINARY_DIR}/cases_sites.cpp ${CMAKE_BINARY_DIR}/graph_sites.cpp)
  # one records file per suite source
  set(SUITE_SITES "")
  foreach(_s npb_cg npb_ep npb_is npb_mg npb_ft poly)
    chalpx_records(${CMAKE_BINARY_DIR}/suite_${_s}_sites.cpp ${CMAKE_SOURCE_DIR}/programs/suites/${_s}.cpp)
    list(APPEND SUITE_SITES ${CMAKE_BINARY_DIR}/suite_${_s}_sites.cpp)
  endforeach()
else()
  message(STATUS "CHALPX plugin: OFF (programs carry no loop records)")
  set(SITES "")
  set(APPS_SITES "")
  set(CASES "")
  set(SUITE_SITES "")
endif()

# the suites (NAS, PolyBench) as programs, in every benchmark binary
set(SUITES programs/suites/npb_common.cpp programs/suites/npb_cg.cpp programs/suites/npb_ep.cpp
  programs/suites/npb_is.cpp programs/suites/npb_mg.cpp programs/suites/npb_ft.cpp programs/suites/poly.cpp
  programs/suites/lulesh.cpp programs/suites/lulesh/lulesh-init.cpp
  ${SUITE_SITES})

# ------------------------------------------------------------ 3. programs
# runtime self-test, no HPX (with the programs and their graph records)
add_executable(selftest programs/selftest.cpp programs/apps.cpp ${APPS_SITES})
target_include_directories(selftest PRIVATE include programs)
target_link_libraries(selftest PRIVATE Threads::Threads)

# the quick learner's self-test on a model machine (no HPX)
add_executable(learner_check programs/learner_check.cpp)
target_include_directories(learner_check PRIVATE include)
# code versions (unroll x prefetch) on one big and one LITTLE core
add_executable(variants programs/variants.cpp)
target_compile_options(variants PRIVATE -O3)

# the plugin's records, checked (no HPX)
add_executable(sites_check programs/sites_check.cpp ${SITES} ${CASES} ${SUITE_SITES})
target_include_directories(sites_check PRIVATE include programs)

# the benchmark; the records are a source file of their own, linked directly
# (not through a static library, which would drop an unreferenced object)
add_executable(chalpx_bench programs/chalpx_bench.cpp programs/kernels.cpp programs/apps.cpp ${SITES} ${SUITES})
target_include_directories(chalpx_bench PRIVATE include programs)
target_link_libraries(chalpx_bench PRIVATE HPX::hpx ${HWLOC_LIB})

# the OpenMP baselines (static, dynamic, guided; libomp), the same
# loops, steps and programs (workloads.hpp), no HPX. Skipped without OpenMP.
# a libomp built for this clang (LLVM runtimes build,
# LLVM_ENABLE_RUNTIMES=openmp) is given with -DCHALPX_OMP_PREFIX=<its install
# prefix>; the scripts pass the clang's own prefix if libomp is there.
set(CHALPX_OMP_PREFIX "" CACHE PATH "install prefix of a libomp for this compiler")
if(CHALPX_OMP_PREFIX)
  file(GLOB _chalpx_omp_tdirs "${CHALPX_OMP_PREFIX}/lib/*-linux-gnu")
  find_library(_chalpx_libomp omp PATHS "${CHALPX_OMP_PREFIX}/lib" "${CHALPX_OMP_PREFIX}/lib64" ${_chalpx_omp_tdirs}
    NO_DEFAULT_PATH)
  if(_chalpx_libomp)
    set(OpenMP_CXX_FLAGS "-fopenmp -I${CHALPX_OMP_PREFIX}/include" CACHE STRING "" FORCE)
    set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "" FORCE)
    set(OpenMP_omp_LIBRARY "${_chalpx_libomp}" CACHE FILEPATH "" FORCE)
    message(STATUS "OpenMP: libomp from ${_chalpx_libomp}")
  else()
    message(WARNING "CHALPX_OMP_PREFIX=${CHALPX_OMP_PREFIX} has no lib/libomp.so")
  endif()
endif()
find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  add_executable(omp_bench programs/omp_bench.cpp programs/kernels.cpp programs/apps.cpp ${SITES} ${SUITES})
  target_include_directories(omp_bench PRIVATE include programs)
  target_link_libraries(omp_bench PRIVATE OpenMP::OpenMP_CXX)
  if(CHALPX_OMP_PREFIX)
    # find that libomp at run time too, not a system one
    get_filename_component(_chalpx_omp_dir "${_chalpx_libomp}" DIRECTORY)
    set_target_properties(omp_bench PROPERTIES BUILD_RPATH "${_chalpx_omp_dir}")
  endif()
  message(STATUS "OpenMP baselines: ON (omp_bench)")
else()
  message(WARNING "OpenMP not found: omp_bench (the OpenMP baselines) is not built")
endif()

# the TBB baselines (work stealing across all cores; auto, simple,
# static, affinity partitioners), the same loops, steps and programs, no HPX.
# oneTBB from -DTBB_DIR=<prefix>/lib/cmake/TBB (the scripts build one in
# /work/$USER/install/__tbb if none is found). Skipped without TBB.
find_package(TBB CONFIG COMPONENTS tbb)
if(TBB_FOUND)
  add_executable(tbb_bench programs/tbb_bench.cpp programs/kernels.cpp programs/apps.cpp ${SITES} ${SUITES})
  target_include_directories(tbb_bench PRIVATE include programs)
  target_link_libraries(tbb_bench PRIVATE TBB::tbb Threads::Threads)
  get_target_property(_chalpx_tbb_loc TBB::tbb LOCATION)
  if(_chalpx_tbb_loc)
    get_filename_component(_chalpx_tbb_dir "${_chalpx_tbb_loc}" DIRECTORY)
    set_target_properties(tbb_bench PROPERTIES BUILD_RPATH "${_chalpx_tbb_dir}")
  endif()
  message(STATUS "TBB baselines: ON (tbb_bench, oneTBB ${TBB_VERSION})")
else()
  message(WARNING "oneTBB not found (set TBB_DIR): tbb_bench (the TBB baselines) is not built")
endif()

# a real neighbour process (STREAM triad, FMA, bursty, spin)
add_executable(corunner programs/corunner.cpp)
target_compile_options(corunner PRIVATE -O2)
find_package(Threads REQUIRED)
target_link_libraries(corunner PRIVATE Threads::Threads)

# LLM co-run: -DCHALPX_LLAMA_SRC=<llama.cpp with chalpx.patch> builds
# llama.cpp (CPU only, ggml's own thread pool, static) with this compiler,
#   llm_drive     the LLM serving loop as a process of its own (baselines)
# and chalpx_bench --colo with the LLM in the same process (ggml's graphs as
# HPX tasks on the cores CHALPX lends it).
set(CHALPX_LLAMA_SRC "" CACHE PATH "llama.cpp source tree with chalpx.patch applied")
if(CHALPX_LLAMA_SRC)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
  add_subdirectory(${CHALPX_LLAMA_SRC} llama EXCLUDE_FROM_ALL)
  add_executable(llm_drive programs/llm/llm_drive.cpp)
  target_include_directories(llm_drive PRIVATE programs/llm)
  target_link_libraries(llm_drive PRIVATE llama ggml Threads::Threads)
  target_compile_definitions(chalpx_bench PRIVATE CHALPX_WITH_LLAMA=1)
  target_link_libraries(chalpx_bench PRIVATE llama ggml)
  message(STATUS "LLM co-run: ON (llama.cpp from ${CHALPX_LLAMA_SRC})")
endif()
