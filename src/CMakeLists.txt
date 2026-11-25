# the library of canoP: settings, Python interpreter and physics, kernels of the solver. The
# simulation (Simulation.h, a template of the dimension) is compiled with each executable; the
# models are those of physics/, loaded at run time.
set(CANOP_SRCS
    python/Physics.h
    python/PythonInterpreter.cpp
    python/PythonInterpreter.h
    scheme/KernelUtils.h
    scheme/RungeKutta.h
    scheme/SchemeOptions.h
    scheme/Slopes.h
    scheme/Update.h
    settings/KalypssoSettings.h
    settings/Settings.cpp
    settings/Settings.h
    Simulation.h
    Simulation_impl.h)

# the shared Kokkos built by canoP (cmake/pykokkos.cmake): its imported targets are only visible in
# the directory of kalypsso-core
if(NOT TARGET Kokkos::kokkos)
  find_package(Kokkos CONFIG REQUIRED)
endif()

# the physics of the models is written in Python with pykokkos (physics/): canoP embeds the Python
# interpreter of the build environment (Python and pybind11: cmake/pykokkos.cmake), found from its
# executable (a venv or a conda environment), and pykokkos runs its kernels with the Kokkos runtime
# of canoP
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sys; print(sys.executable)"
  OUTPUT_VARIABLE CANOP_PYTHON_EXECUTABLE
  OUTPUT_STRIP_TRAILING_WHITESPACE)
message(STATUS "canoP: physics with pykokkos (python ${CANOP_PYTHON_EXECUTABLE}, kernels in ${CMAKE_BINARY_DIR}/pykokkos_cache)")

add_library(canop ${CANOP_SRCS})
target_include_directories(canop PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(canop PRIVATE kalypsso_warnings)
target_link_libraries(canop PUBLIC Kokkos::kokkos kalypsso::log kalypsso::core kalypsso::mpiUtils
                                   kalypsso::p4est_wrap)
target_link_libraries(canop PUBLIC pybind11::embed)
target_compile_definitions(
  canop
  PRIVATE CANOP_PYTHON_EXECUTABLE="${CANOP_PYTHON_EXECUTABLE}" CANOP_PYTHON_PATH="${CANOP_PYTHON_PATH}"
          CANOP_PHYSICS_DIR="${CMAKE_SOURCE_DIR}/physics"
          CANOP_KOKKOS_LIB_DIR="$<TARGET_FILE_DIR:Kokkos::kokkoscore>"
          CANOP_PYKOKKOS_CACHE_DIR="${CMAKE_BINARY_DIR}/pykokkos_cache"
          CANOP_OPENMP_ROOT="${CANOP_OPENMP_ROOT}")
add_library(canop::canop ALIAS canop)
if(CANOP_BLOCK_TEAM_POLICY)
  target_compile_definitions(canop PUBLIC CANOP_BLOCK_TEAM_POLICY)
endif()

# one executable per dimension: canoP_2d, canoP_3d
foreach(DIM 2 3)
  set(EXE_NAME "canoP_${DIM}d")
  add_executable(${EXE_NAME} canoP.cpp)
  target_compile_definitions(${EXE_NAME} PRIVATE CANOP_DIM=${DIM})
  target_link_libraries(${EXE_NAME} PRIVATE kalypsso_warnings)
  target_link_libraries(
    ${EXE_NAME}
    PRIVATE canop::canop
            kalypsso::core
            kalypsso::log
            kalypsso::p4est_wrap
            kalypsso::config
            Kokkos::kokkos
            kalypsso::monitoring)
  if(KALYPSSO_CORE_USE_CPPTRACE)
    target_link_libraries(${EXE_NAME} PRIVATE cpptrace::cpptrace)
  endif()
  # pykokkos-base is built with each executable, alongside kalypsso-core and the library canop
  add_dependencies(${EXE_NAME} pykokkos_base)
  # macOS: kalypsso-core imports the libraries it builds (cnpy, spdlog, p4est, sc) by their file
  # only: CMake does not know their install name (@rpath/...) and adds their directories to the
  # rpath of the executables on Linux only ("dyld: Library not loaded: @rpath/libcnpy.dylib")
  if(APPLE)
    foreach(_canop_lib cnpy spdlog sc p4est sc::sc p4est::p4est)
      if(TARGET ${_canop_lib})
        get_target_property(_canop_type ${_canop_lib} TYPE)
        get_target_property(_canop_location ${_canop_lib} IMPORTED_LOCATION)
        if(_canop_type STREQUAL "SHARED_LIBRARY" AND _canop_location)
          get_filename_component(_canop_dir ${_canop_location} DIRECTORY)
          set_property(TARGET ${EXE_NAME} APPEND PROPERTY BUILD_RPATH ${_canop_dir})
        endif()
      endif()
    endforeach()
  endif()
endforeach()
