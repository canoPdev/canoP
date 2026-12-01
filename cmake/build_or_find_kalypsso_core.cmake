# Two alternatives:
#
# 1. If CANOP_KALYPSSO_CORE_BUILD is ON, we download kalypsso-core sources and build them using FetchContent (which
#    actually uses add_subdirectory)
# 2. If CANOP_KALYPSSO_CORE_BUILD is OFF (default), we don't build kalypsso-core, but use find_package for setup
#    (you must have kalypsso_core already installed)

#
# Does canoP builds kalypsso-core ?
#
option(CANOP_KALYPSSO_CORE_BUILD "Turn ON if you want to build kalpysso-core (default: OFF)" OFF)

#
# Option to use git (instead of tarball release) for downloading kalypsso-core
#
option(CANOP_KALYPSSO_CORE_USE_GIT
       "Turn ON if you want to use git to download kalypsso-core sources (default: OFF)" OFF)

# check if user requested a build of kalypsso-core
if(CANOP_KALYPSSO_CORE_BUILD)

  message("[canoP / kalypsso-core] Building kalypsso-core from source")

  set_property(DIRECTORY PROPERTY EP_BASE ${CMAKE_BINARY_DIR}/external)

  # kalypsso-core default build options

  # set install path
  list(APPEND CANOP_KALYPSSO_CORE_CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${KALYPSSO_CORE_INSTALL_DIR})

  # find_package(Git REQUIRED)
  include(FetchContent)

  if(CANOP_KALYPSSO_CORE_USE_GIT)
    FetchContent_Declare(
      kalypsso_core_external
      SYSTEM
      GIT_REPOSITORY https://github.com/kalypsso-dev/kalypsso-core.git
      GIT_TAG main)
  else()
    # Cuda or HIP with the shared Kokkos of canoP (cmake/pykokkos.cmake): no relocatable device code,
    # so the device functions of kalypsso-core must be in its headers. The patches move them there:
    # a series applied in order, the first for Cuda, the second (on top of it) for HIP too. A series
    # applied further than needed is kept (it changes nothing for the other backends).
    set(_canop_patches ${PROJECT_SOURCE_DIR}/cmake/patches/kalypsso-core-cuda-device-code-in-headers.patch
                       ${PROJECT_SOURCE_DIR}/cmake/patches/kalypsso-core-hip-device-code-in-headers.patch)
    if(KALYPSSO_CORE_KOKKOS_BACKEND STREQUAL "Cuda")
      set(_canop_patches_needed 1)
    elseif(KALYPSSO_CORE_KOKKOS_BACKEND STREQUAL "HIP")
      set(_canop_patches_needed 2)
    else()
      set(_canop_patches_needed 0)
    endif()
    if(_canop_patches_needed GREATER 0)
      find_package(Git REQUIRED)
      # the number of patches of the series already applied: the last one that can be reverted
      set(_canop_patches_applied 0)
      list(LENGTH _canop_patches _canop_n)
      foreach(_i RANGE ${_canop_n})
        if(_i EQUAL 0)
          continue()
        endif()
        math(EXPR _k "${_canop_n} - ${_i}")
        list(GET _canop_patches ${_k} _canop_patch)
        execute_process(
          COMMAND ${GIT_EXECUTABLE} apply --reverse --check ${_canop_patch}
          WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/external/kalypsso-core
          RESULT_VARIABLE _canop_result
          OUTPUT_QUIET ERROR_QUIET)
        if(_canop_result EQUAL 0)
          math(EXPR _canop_patches_applied "${_k} + 1")
          break()
        endif()
      endforeach()
      while(_canop_patches_applied LESS _canop_patches_needed)
        list(GET _canop_patches ${_canop_patches_applied} _canop_patch)
        execute_process(
          COMMAND ${GIT_EXECUTABLE} apply ${_canop_patch}
          WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/external/kalypsso-core
          RESULT_VARIABLE _canop_result)
        if(NOT _canop_result EQUAL 0)
          message(
            FATAL_ERROR
              "[canoP / kalypsso-core] cannot apply ${_canop_patch} to external/kalypsso-core "
              "(needed by ${KALYPSSO_CORE_KOKKOS_BACKEND} with a shared Kokkos): has kalypsso-core changed?")
        endif()
        message("[canoP / kalypsso-core] applied ${_canop_patch} (${KALYPSSO_CORE_KOKKOS_BACKEND}, shared Kokkos)")
        math(EXPR _canop_patches_applied "${_canop_patches_applied} + 1")
      endwhile()
    endif()
    FetchContent_Declare(kalypsso_core_external SYSTEM SOURCE_DIR
                                                ${PROJECT_SOURCE_DIR}/external/kalypsso-core)
  endif()

  # Import kalypsso-core targets (download, and call add_subdirectory)
  FetchContent_MakeAvailable(kalypsso_core_external)

  if(TARGET kalypsso::core)
    message("[canoP / kalypsso-core] kalypsso-core found (using FetchContent)")
    set(CANOP_KALYPSSO_CORE_FOUND True)
    set(HAVE_KALYPSSO_CORE 1)
  else()
    message(
      "[canoP / kalypsso-core] we shouldn't be here. We've just integrated kalypsso-core build into canoP build !"
    )
  endif()

  set(CANOP_KALYPSSO_CORE_BUILTIN TRUE)

else()

  #
  # check if an already installed kalypsso-core exists
  #
  find_package(kalypsso-core 1.0.0 CONFIG REQUIRED)

  if(TARGET kalypsso::core)

    message("[canoP / kalypsso-core] kalypsso-core found via find_package")
    set(CANOP_KALYPSSO_CORE_FOUND True)
    set(HAVE_KALYPSSO_CORE 1)

  else()

    message(
      FATAL_ERROR
        "[canoP / kalypsso-core] kalypsso-core is required but not found by find_package. Please adjust your env variable CMAKE_PREFIX_PATH (or kalypsso_core_ROOT) to where kalypsso-core is installed on your machine !"
    )

  endif()

endif()

#
# HDF5 without its high level library (e.g. spack hdf5~hl): kalypsso-core headers include <hdf5_hl.h> but use none of
# its functions (H5LT, H5IM, H5DS, H5TB, H5PT). When hdf5.h is found but hdf5_hl.h is not, give kalypsso-core (and
# its users) an empty hdf5_hl.h.
#
if(TARGET kalypsso::core)
  get_target_property(_canop_kc_target kalypsso::core ALIASED_TARGET)
  if(NOT _canop_kc_target)
    set(_canop_kc_target kalypsso::core)
  endif()
  get_target_property(_canop_kc_imported ${_canop_kc_target} IMPORTED)

  # include directories seen when compiling kalypsso-core and its users
  set(_canop_inc_dirs ${HDF5_INCLUDE_DIRS} ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
  set(_canop_props INTERFACE_INCLUDE_DIRECTORIES)
  if(NOT _canop_kc_imported)
    list(APPEND _canop_props INCLUDE_DIRECTORIES)
  endif()
  foreach(_prop IN LISTS _canop_props)
    get_target_property(_dirs ${_canop_kc_target} ${_prop})
    if(_dirs)
      list(APPEND _canop_inc_dirs ${_dirs})
    endif()
  endforeach()
  foreach(_env CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH)
    if(DEFINED ENV{${_env}})
      string(REPLACE ":" ";" _dirs "$ENV{${_env}}")
      list(APPEND _canop_inc_dirs ${_dirs})
    endif()
  endforeach()
  list(FILTER _canop_inc_dirs EXCLUDE REGEX "\\$<") # generator expressions
  list(REMOVE_DUPLICATES _canop_inc_dirs)

  unset(_canop_hdf5_h CACHE)
  unset(_canop_hdf5_hl_h CACHE)
  find_file(
    _canop_hdf5_h hdf5.h
    PATHS ${_canop_inc_dirs}
    NO_DEFAULT_PATH)
  find_file(
    _canop_hdf5_hl_h hdf5_hl.h
    PATHS ${_canop_inc_dirs}
    NO_DEFAULT_PATH)

  if(_canop_hdf5_h AND NOT _canop_hdf5_hl_h)
    set(_canop_stub_dir ${CMAKE_BINARY_DIR}/hdf5_hl_stub)
    file(
      WRITE ${_canop_stub_dir}/hdf5_hl.h
      "/* Generated by canoP (cmake/build_or_find_kalypsso_core.cmake): this HDF5 has no high level library.\n"
      " * kalypsso-core includes <hdf5_hl.h> without using it. */\n"
      "#pragma once\n"
      "#include <hdf5.h>\n")
    if(_canop_kc_imported)
      set_property(
        TARGET ${_canop_kc_target}
        APPEND
        PROPERTY INTERFACE_INCLUDE_DIRECTORIES ${_canop_stub_dir})
    else()
      target_include_directories(${_canop_kc_target} SYSTEM PUBLIC $<BUILD_INTERFACE:${_canop_stub_dir}>)
    endif()
    message("[canoP / kalypsso-core] HDF5 without hdf5_hl.h (${_canop_hdf5_h}): empty hdf5_hl.h in ${_canop_stub_dir}")
  endif()
endif()
