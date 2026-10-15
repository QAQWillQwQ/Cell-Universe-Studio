cmake_minimum_required(VERSION 3.20)
project(cell_genesis_cell_lumen_backend LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The default is the complete source snapshot inside this repository. An
# explicit override is useful only for reproducing a separately audited source.
set(CELLUNIVERSE_CPP_ROOT "${CMAKE_CURRENT_LIST_DIR}/../algorithms/CellLumen"
    CACHE PATH "Cell Lumen source tree")
foreach(required src/CellLumen.cpp includes/NeuralControllerProcess.hpp lib/yaml-cpp/CMakeLists.txt tests/standalone_candidate_ledger_audit.cc)
    if(NOT EXISTS "${CELLUNIVERSE_CPP_ROOT}/${required}")
        message(FATAL_ERROR "Incomplete Cell Lumen sources: ${CELLUNIVERSE_CPP_ROOT}/${required}")
    endif()
endforeach()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
# MSVC's legacy /openmp implements 2.0, while the scientific loops use
# collapse and min/max reductions from newer OpenMP. Serial preserves semantics.
if(MSVC)
    set(_openmp_default OFF)
else()
    set(_openmp_default ON)
endif()
option(CELL_LUMEN_ENABLE_OPENMP "Enable a compiler with OpenMP 3.1 or newer" ${_openmp_default})
if(CELL_LUMEN_ENABLE_OPENMP)
    find_package(OpenMP QUIET)
endif()
find_package(Threads REQUIRED)
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory("${CELLUNIVERSE_CPP_ROOT}/lib/yaml-cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/yaml-cpp" EXCLUDE_FROM_ALL)

function(cell_lumen_target_settings target)
    target_include_directories(${target} PRIVATE
        "${CELLUNIVERSE_CPP_ROOT}/includes"
        "${CELLUNIVERSE_CPP_ROOT}/src"
        "${CELLUNIVERSE_CPP_ROOT}/lib/yaml-cpp/include"
        ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(${target} PRIVATE ${OpenCV_LIBS} yaml-cpp Threads::Threads)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(MSVC)
        # M_PI is used in the historical scientific code. UTF-8 preserves YAML
        # identifiers and paths on Windows builds, including team member names.
        target_compile_definitions(${target} PRIVATE _USE_MATH_DEFINES NOMINMAX WIN32_LEAN_AND_MEAN)
        target_compile_options(${target} PRIVATE /utf-8 /bigobj)
        target_link_options(${target} PRIVATE /MANIFEST:EMBED
            "/MANIFESTINPUT:${CMAKE_CURRENT_LIST_DIR}/windows_backend.manifest")
    else()
        target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:-O3>)
    endif()
    if(APPLE)
        target_link_options(${target} PRIVATE -Wl,-dead_strip_dylibs)
    endif()
endfunction()

add_executable(celluniverse
    CellLumenMain.cpp
    LineageTreeCreatorStub.cpp
    "${CELLUNIVERSE_CPP_ROOT}/src/CellLumen.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/NeuralCellController.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/IrregularBodyReconciler.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/StandaloneCandidateLedger.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/StandaloneProfileShadowRouter.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/StandaloneRuntimeProfileSelector.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/TemporalMedianPeakRescue.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/CsvHandler.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/EmbryoBrightTracker.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/Frame.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/ImageHandler.cpp"
    "${CELLUNIVERSE_CPP_ROOT}/src/Ellipsoid.cpp")
cell_lumen_target_settings(celluniverse)

add_executable(standalone_candidate_ledger_audit
    "${CELLUNIVERSE_CPP_ROOT}/tests/standalone_candidate_ledger_audit.cc"
    "${CELLUNIVERSE_CPP_ROOT}/src/StandaloneCandidateLedger.cpp")
cell_lumen_target_settings(standalone_candidate_ledger_audit)

# Installation is a staging operation. Runtime libraries (OpenCV/OpenMP) must
# still be collected and signed by the platform packaging step.
install(TARGETS celluniverse standalone_candidate_ledger_audit RUNTIME DESTINATION bin)

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_executable(native_portability_process_test native_portability_process_test.cpp)
    cell_lumen_target_settings(native_portability_process_test)
    add_test(NAME native_portability_process
        COMMAND native_portability_process_test "${Python3_EXECUTABLE}")
    set_tests_properties(native_portability_process PROPERTIES TIMEOUT 30)
endif()
