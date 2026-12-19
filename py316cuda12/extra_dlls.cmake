# py316cuda12/extra_dlls.cmake
#
# Loaded through  -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=<absolute path to this file>
# (CMake >= 3.24), so nothing inside the PyTorch tree has to be edited.
#
# Installs every file listed in the environment variable PT_EXTRA_DLLS
# (";"-separated absolute paths) into torch/lib, the directory where
# cmake/PostBuildSteps.cmake already puts the CUDA DLLs.
#
# The workflow lists only DLLs that the loader trace (cbdlog) showed python.exe
# loading from torch/lib and that upstream does not bundle: the eight cuDNN 9
# DLLs, the two newest VC++ runtime DLLs, and (when USE_CUSPARSELT / USE_CUDSS
# are "1") cuSPARSELt and cuDSS, which the workflow looks up by searching.
#
# A missing file stops the configure step at once, so a typo costs minutes
# instead of the multi-hour compile.

if(NOT WIN32)
  return()
endif()

set(_pt_extra "$ENV{PT_EXTRA_DLLS}")
if("${_pt_extra}" STREQUAL "")
  message(STATUS "extra_dlls: PT_EXTRA_DLLS is empty, nothing to bundle")
  return()
endif()

get_property(_pt_done GLOBAL PROPERTY PT_EXTRA_DLLS_DONE)
if(_pt_done)
  return()
endif()
set_property(GLOBAL PROPERTY PT_EXTRA_DLLS_DONE TRUE)

foreach(_pt_raw IN LISTS _pt_extra)
  file(TO_CMAKE_PATH "${_pt_raw}" _pt_dll)
  if(NOT EXISTS "${_pt_dll}")
    message(FATAL_ERROR "extra_dlls: file not found: ${_pt_dll}")
  endif()
  install(FILES "${_pt_dll}" DESTINATION lib)
  message(STATUS "extra_dlls: bundling ${_pt_dll}")
endforeach()
