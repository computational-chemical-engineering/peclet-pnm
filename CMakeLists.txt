cmake_minimum_required(VERSION 3.24)

# -- Supported platform -------------------------------------------------------------------------
# Wheels exist for Linux (x86-64 and aarch64), Windows x64 and macOS arm64; anywhere else pip falls
# back to THIS source distribution, and the build dies inside project() with "No CMAKE_CXX_COMPILER
# could be found" -- a message about a missing compiler when the real answer is usually "not this
# operating system". Say the real answer first. A source build on a supported platform is fine and
# is exactly what the sdist is for; it is the unknown ones that get stopped here.
# (History: a Windows user met the CMake message on 2026-09-13; the wheel probe that followed showed
#  Windows and macOS build cleanly, so they became supported rather than rejected. Linux keeps the
#  OpenMP host backend; Windows and macOS get Serial, because AppleClang ships no OpenMP and MSVC
#  reports 2.0 whatever runtime is selected. suite/docs/RELEASE_PREP.md section 11.1.)
cmake_host_system_information(RESULT PECLET_HOST_OS QUERY OS_NAME)
if(NOT PECLET_HOST_OS MATCHES "^(Linux|Windows|macOS|Darwin)$" AND NOT PECLET_ALLOW_UNSUPPORTED_PLATFORM)
  message(FATAL_ERROR
    "peclet-pnm is built and tested on Linux, Windows and macOS; this host reports ${PECLET_HOST_OS}.\n"
    "  Nothing here is known to be wrong with your platform -- it has simply never been tried.\n"
    "  To try it anyway, configure with -DPECLET_ALLOW_UNSUPPORTED_PLATFORM=ON and tell us how it\n"
    "  went: https://github.com/computational-chemical-engineering/peclet/issues\n"
    "  To run peclet right now with no install at all, open the quick start in a browser --\n"
    "    https://colab.research.google.com/github/computational-chemical-engineering/peclet/blob/main/docs/notebooks/quickstart_sphere.ipynb")
endif()

# One version source: pyproject.toml (`version = "x.y.z"`). packaging/pyproject-cuda.toml,
# CITATION.cff and docs/Doxyfile carry the same number and are checked against it by the suite's
# release pre-flight (../tools/release/check_release_state.sh).
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" _peclet_pnm_version_line REGEX "^version")
string(REGEX REPLACE "^version *= *\"([^\"]+)\".*$" "\\1" PECLET_PNM_VERSION "${_peclet_pnm_version_line}")
if(NOT PECLET_PNM_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+")
  message(FATAL_ERROR "could not read the version from pyproject.toml (got '${_peclet_pnm_version_line}')")
endif()
project(peclet_pnm VERSION ${PECLET_PNM_VERSION} LANGUAGES CXX)


# MSVC: the templated Kokkos translation units blow past the COFF section limit -- measured on the
# 2026-09-13 wheel probe, flow_solver_colocated.cpp raised "C1128: number of sections exceeded
# object file format limit". /bigobj raises it; there is no downside and no other compiler needs it.
if(MSVC)
  add_compile_options(/bigobj)
endif()

# peclet.pnm — pore-network extraction from SDF geometry (Kokkos GPU compute + the pure-C++ SDFReader
# VTI reader), as an importable Python module. Split out of peclet-flow (2026-07): the CFD solve lives
# in peclet.flow; this package is the "pnm_from_sdf" extraction feature on its own.
#
# The Kokkos backend (CUDA / HIP / OpenMP) is selected by the install prefix
# (extern/install/<backend>, built by ../tools/bootstrap_deps.sh), exactly like flow/dem.
#
# Build (nanobind is found via the active interpreter):
#   cmake -S . -B build -DCMAKE_PREFIX_PATH="$PWD/../extern/install/nvidia-cuda"
#   cmake --build build -j        ->  build/peclet/pnm/_pnm.*.so   (import as peclet.pnm)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Redistributable single-GPU CUDA wheel: libcudart is provided by the `nvidia-cuda-runtime` PyPI
# dependency (installed to site-packages/nvidia/cu13/lib), not the system. Mirrors peclet-flow.
option(PECLET_CUDA_RUNTIME_WHEEL "RPATH the module to the nvidia-cuda-runtime wheel's libcudart" OFF)

# Multi-rank: -DPECLET_PNM_MPI=ON links MPI + exposes mpi_rank/mpi_size/mpi_block and
# extract_pore_network_mpi (the distributed extraction on the core ORB decomposition, bit-exact to
# single-rank). OFF (default) leaves the single-rank module byte-identical. Mirrors PECLET_FLOW_MPI.
option(PECLET_PNM_MPI "Build the pnm module with the distributed (MPI) extraction exposed" OFF)

# Tests: -DPECLET_PNM_BUILD_TESTS=ON registers the single-rank C++ contract (tests/kokkos), the
# Python binding smoke + the 7199-pore packing_ring gate (tests/python; the gate SKIPS when the
# suite data file is absent) and, with PECLET_PNM_MPI, the distributed np=1,2,4 suite
# (tests/kokkos_mpi). OFF by default so wheel builds are unaffected; ON in CI and the dev recipe.
option(PECLET_PNM_BUILD_TESTS "Build and register the pnm test suites (ctest)" OFF)

# Dependencies via the vendored PecletDeps helper: an installed Kokkos prefix + sibling checkout for
# the dev/suite build, or FetchContent-built Kokkos + fetched core headers for a self-contained
# sdist/wheel (cibuildwheel). See cmake/PecletDeps.cmake.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(PecletDeps)
peclet_require_kokkos()
peclet_require_nanobind()
peclet_sibling_include(peclet-core "${PECLET_CORE_TAG}" "../core" PECLET_CORE_INCLUDE)

# pnm — pore-network extraction (Kokkos compute + pure-C++ SDFReader VTI reader).
# NB_STATIC: bundle nanobind's runtime into the module. NOMINSIZE: nanobind's -Os is rejected by nvcc
# since the Kokkos device sources compile as CXX through the launch compiler. The extension is
# assembled into the PEP-420 peclet namespace as `peclet.pnm` (private `_pnm` re-exported by
# peclet/pnm/__init__.py, kept as a plain file under packaging/ and staged into <build>/peclet/... so
# `PYTHONPATH=<build> python …` works in the dev loop too).
nanobind_add_module(pnm NB_STATIC NOMINSIZE src/pnm_bindings.cpp src/sdf_reader.cpp)
set_target_properties(pnm PROPERTIES OUTPUT_NAME _pnm        # -> peclet.pnm._pnm (NB_MODULE(_pnm))
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/peclet/pnm")
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/packaging/pnm_init.py
               ${CMAKE_CURRENT_BINARY_DIR}/peclet/pnm/__init__.py COPYONLY)
# Type stub of the extension (packaging/_pnm.pyi), staged beside it with the PEP 561 marker. It is
# generated against an MPI-enabled host build, so it also lists the distributed names; after
# changing a binding, regenerate it and drop the build-specific constant value:
#   PYTHONPATH=<build> python -m nanobind.stubgen -m peclet.pnm._pnm -o packaging/_pnm.pyi
#   sed -i "s/^execution_space: str = .*/execution_space: str/" packaging/_pnm.pyi
# tests/python/test_stub_sync.py (ctest pnm_python_stub_sync) fails when a public name is missing.
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/packaging/_pnm.pyi
               ${CMAKE_CURRENT_BINARY_DIR}/peclet/pnm/_pnm.pyi COPYONLY)
file(TOUCH ${CMAKE_CURRENT_BINARY_DIR}/peclet/pnm/py.typed)
target_include_directories(pnm PRIVATE src "${PECLET_CORE_INCLUDE}")
target_link_libraries(pnm PRIVATE Kokkos::kokkos)
# Morse route stages: src/morse/stages.cpp is the only TU that
# includes the src/morse kernels, compiled in its own target with floating-point contraction OFF on
# both backends (-ffp-contract=off host, --fmad=false CUDA; checked by the pnm_morse_nofma ctest) so
# the kernels transcribed from the study's numba oracle are bitwise. The binding TU and the default
# extraction path keep their own flags.
add_library(pnm_morse_stages STATIC src/morse/stages.cpp)
set_target_properties(pnm_morse_stages PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(pnm_morse_stages PUBLIC src PRIVATE "${PECLET_CORE_INCLUDE}")
target_link_libraries(pnm_morse_stages PRIVATE Kokkos::kokkos)
target_compile_options(pnm_morse_stages PRIVATE -ffp-contract=off)
if(Kokkos_ENABLE_CUDA)
  target_compile_options(pnm_morse_stages PRIVATE --fmad=false)
endif()
target_link_libraries(pnm PRIVATE pnm_morse_stages)
# HIP/lld strictness: nanobind's --gc-sections can drop Kokkos SharedAllocationRecord<HIPSpace>
# vtables it only later finds referenced. Keep sections on HIP (nvcc/ld is lenient).
if(Kokkos_ENABLE_HIP)
  target_link_options(pnm PRIVATE -Wl,--no-gc-sections)
  # HIP/lld experiment 1 (docs/RELEASE.md §8): nanobind sets CXX_VISIBILITY_PRESET hidden, and under hipcc
  # the host objects then reference the Kokkos SharedAllocationRecord / shared_ptr control-block vtables
  # as hidden symbols that nothing defines ("undefined hidden symbol: vtable for ..."). Default visibility
  # on the HIP path only; CUDA/OpenMP builds are untouched.
  set_target_properties(pnm PROPERTIES CXX_VISIBILITY_PRESET default)
endif()

# Distributed (MPI) extraction: compile the binding TU with the gating flag + link MPI (the core
# grid halo lives in the header-only PECLET_CORE_INCLUDE). Mirrors flow's PECLET_FLOW_MPI wiring.
if(PECLET_PNM_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_compile_definitions(pnm PRIVATE PECLET_PNM_MPI=1)
  target_link_libraries(pnm PRIVATE MPI::MPI_CXX)
  target_compile_definitions(pnm_morse_stages PRIVATE PECLET_PNM_MPI=1)
  target_link_libraries(pnm_morse_stages PRIVATE MPI::MPI_CXX)
  message(STATUS "pnm: distributed extraction ENABLED (MPI)")
endif()

# Redistributable CUDA wheel: point the module at the nvidia-cuda-runtime wheel's libcudart via a
# relative $ORIGIN RPATH (peclet/pnm -> site-packages -> nvidia/cu13/lib).
if(PECLET_CUDA_RUNTIME_WHEEL)
  set_target_properties(pnm PROPERTIES
    INSTALL_RPATH "$ORIGIN/../../nvidia/cu13/lib" INSTALL_RPATH_USE_LINK_PATH OFF)
endif()

# --- tests (one tree per backend: the same Kokkos/MPI targets + core headers as the module) -----
if(PECLET_PNM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/kokkos)
  if(PECLET_PNM_MPI)
    add_subdirectory(tests/kokkos_mpi)
  endif()
  # Python binding tests run against the module staged in this build tree (PYTHONPATH=<build>).
  add_test(NAME pnm_python_vti_header
           COMMAND "${Python_EXECUTABLE}" -m pytest -q
                   "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_vti_header.py")
  add_test(NAME pnm_python_smoke
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_smoke.py")
  # labels= entry (docs/network_solve.md): pnm's own ascent labels reproduce the
  # default extract_network_flow bitwise; anchors; out-of-contract inputs raise.
  add_test(NAME pnm_python_labels
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_labels.py")
  # Moment frame: pore/patch offsets unwrapped by connectivity — a patch longer than L/2
  # against its exact centroid and moments; a box-wrapping patch keeps the old frame, flagged.
  add_test(NAME pnm_python_frame
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_frame.py")
  # Film ties: equal-hop film faces shared 1/m by their core
  # patches, against an independent numpy oracle; capacity overflow raises.
  add_test(NAME pnm_python_film_split
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_film_split.py")
  # Morse route scene ingestion + candidate queries:
  # mismatch against a numpy SDF, the axes-swapped scene and out-of-scope scenes raise, LeafTable,
  # phi bitwise across bin counts, Verlet radii and Verlet lists.
  add_test(NAME pnm_python_morse_scene
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_morse_scene.py")
  # Morse route ASC pass 1: start set, ascents to the body centres of a
  # sphere lattice with |S| = 8, bitwise inertness to Verlet radius / bins / start order, min-norm.
  add_test(NAME pnm_python_morse_ascend
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_morse_ascend.py")
  # Morse route CERT: the DERIV (b) plateau window of three rotated boxes
  # at its segment midpoint (M.6 .11), a certified lattice maximum, the M.1.1 share flag.
  add_test(NAME pnm_scene_plateau
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_morse_cert.py")
  # Morse route hypot_cr: 10^4 rows + 2000 midpoint-guard rows
  # (REVIEW-D1p F4) correctly rounded on the execution space and the host loop (exact integer
  # reference); hypot="libm" host only.
  add_test(NAME pnm_morse_hypot_cr
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_morse_hypot.py")
  # Morse route public entry: the derived corner is the scene's
  # corner, a sphere lattice's 8 pores, P7 = a plain labels= call, the argument throws.
  add_test(NAME pnm_python_morse_entry
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_morse_entry.py")
  # Morse route P8 window rays: a 2x2x2 sphere
  # lattice at R = a/2 and 0.45a, 24 windows, R_ins, normals, centroids, area, no cap / G-OVL hit.
  add_test(NAME pnm_scene_lattice
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_scene_lattice.py")
  # Junction-law network solve (docs/network_solve.md), single rank: pnm vs the reference
  # oracle on a small stored fixture (G6.1/G6.5-small) and bitwise run-to-run (G6.2-small).
  add_test(NAME pnm_netsolve
           COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_netsolve.py")
  # The 7199-pore gate needs the suite's ring packing (../flow/data, not shipped with this repo):
  # the script exits 77 when the file is absent and ctest reports the test as SKIPPED, not passed.
  set(PECLET_PNM_PACKING_RING_VTI "${CMAKE_CURRENT_SOURCE_DIR}/../flow/data/packing_ring.vti"
      CACHE FILEPATH "The 256^3 ring-packing SDF the packing_ring gate extracts (7199 pores)")
  add_test(NAME pnm_python_packing_ring
           COMMAND "${Python_EXECUTABLE}"
                   "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_packing_ring.py"
                   "${PECLET_PNM_PACKING_RING_VTI}")
  set_tests_properties(pnm_python_smoke pnm_python_labels pnm_python_frame pnm_python_film_split
                       pnm_python_morse_scene pnm_python_morse_ascend pnm_scene_plateau
                       pnm_morse_hypot_cr pnm_python_morse_entry pnm_scene_lattice pnm_netsolve
                       pnm_python_packing_ring PROPERTIES
    ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(pnm_python_packing_ring pnm_scene_plateau PROPERTIES SKIP_RETURN_CODE 77)
  # The entry points refuse a wrong-length triple, NaN/Inf, a non-positive spacing or a negative
  # count with ValueError naming the parameter, and a valid call still passes
  # (src/pnm_bindings_checks.hpp).
  add_test(NAME pnm_python_input_validation
           COMMAND "${Python_EXECUTABLE}" -m pytest -q -p no:cacheprovider
                   "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_input_validation.py")
  set_tests_properties(pnm_python_input_validation PROPERTIES
    ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}")
  # The shipped type stub packaging/_pnm.pyi lists every public name of the extension.
  add_test(NAME pnm_python_stub_sync
           COMMAND "${Python_EXECUTABLE}" -m pytest -q -p no:cacheprovider
                   "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_stub_sync.py")
  set_tests_properties(pnm_python_stub_sync PROPERTIES
    ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}")
  # Distributed junction-law solve (docs/network_solve.md): np 1/2/4
  # vs the single-rank solve on the pnm_netsolve fixture (G6.4-small; np 1 bitwise).
  if(PECLET_PNM_MPI)
    set(_pnm_mpirun "${MPIEXEC_EXECUTABLE}")
    if(NOT _pnm_mpirun)
      set(_pnm_mpirun /usr/bin/mpirun)
    endif()
    separate_arguments(_pnm_py_preflags NATIVE_COMMAND "${MPIEXEC_PREFLAGS}")
    foreach(np 1 2 4)
      add_test(NAME pnm_netsolve_mpi_np${np}
               COMMAND ${_pnm_mpirun} -np ${np} ${_pnm_py_preflags} "${Python_EXECUTABLE}"
                       "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_netsolve_mpi.py")
      set_tests_properties(pnm_netsolve_mpi_np${np} PROPERTIES PROCESSORS ${np} LABELS mpi
                           ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}")
    endforeach()
    # Distributed Morse entry: the sphere-lattice cases
    # R = a/2 and 0.45a through extract_network_flow_mpi(segmentation="morse") vs the single-rank call.
    foreach(np 1 2 4)
      add_test(NAME pnm_scene_mpi_np${np}
               COMMAND ${_pnm_mpirun} -np ${np} ${_pnm_py_preflags} "${Python_EXECUTABLE}"
                       "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_scene_mpi.py")
      set_tests_properties(pnm_scene_mpi_np${np} PROPERTIES PROCESSORS ${np} LABELS mpi
                           ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR};OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
    endforeach()
  endif()
endif()

# --- pip / scikit-build-core install rule -------------------------------------------------------
if(DEFINED SKBUILD)
  install(TARGETS pnm LIBRARY DESTINATION peclet/pnm COMPONENT python)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/packaging/pnm_init.py
          DESTINATION peclet/pnm RENAME __init__.py COMPONENT python)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/packaging/_pnm.pyi
                ${CMAKE_CURRENT_BINARY_DIR}/peclet/pnm/py.typed
          DESTINATION peclet/pnm COMPONENT python)
endif()
