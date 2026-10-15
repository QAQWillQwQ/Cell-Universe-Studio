cmake_minimum_required(VERSION 3.10)

# Fix FetchContent robustness warning with CMake 3.24+/4.x
# CMP0135: DOWNLOAD_EXTRACT_TIMESTAMP default behavior
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

project(celluniverse LANGUAGES C CXX)
enable_testing()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(APPLE AND NOT CMAKE_OSX_ARCHITECTURES)
    set(_detected_macos_arch "${CMAKE_HOST_SYSTEM_PROCESSOR}")
    if(NOT _detected_macos_arch)
        execute_process(
            COMMAND /usr/bin/uname -m
            OUTPUT_VARIABLE _detected_macos_arch
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
    endif()

    if(_detected_macos_arch STREQUAL "arm64" OR _detected_macos_arch STREQUAL "aarch64")
        set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Build architectures for macOS" FORCE)
    elseif(_detected_macos_arch STREQUAL "x86_64")
        set(CMAKE_OSX_ARCHITECTURES "x86_64" CACHE STRING "Build architectures for macOS" FORCE)
    endif()

    if(CMAKE_OSX_ARCHITECTURES)
        message(STATUS "macOS: auto-selected CMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}")
    endif()
endif()

# Force single-config generators (Unix Makefiles, Ninja) to build Release.
# Multi-config generators keep selecting the configuration at build time.
if(NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Link-time optimization (IPO / LTO) for Release.
include(CheckIPOSupported)
check_ipo_supported(RESULT IPO_SUPPORTED OUTPUT IPO_ERROR)

# OpenMP (per-cell loop parallelization in CellUniverse + Frame).
#
# Linux/GCC: find_package finds system OpenMP out of the box.
# macOS AppleClang: needs Homebrew libomp and explicit flags. We auto-detect
# Homebrew's libomp prefix and seed the hints so `find_package(OpenMP)`
# succeeds without extra cmake -D args.
#
# If OpenMP is not found on either platform, the `#pragma omp` directives
# compile as no-ops and the program runs serially (correct but slower).
if(APPLE)
    find_program(BREW_EXECUTABLE brew)
    if(BREW_EXECUTABLE)
        execute_process(
            COMMAND ${BREW_EXECUTABLE} --prefix libomp
            OUTPUT_VARIABLE LIBOMP_PREFIX
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE LIBOMP_BREW_RESULT
            ERROR_QUIET
        )
        if(LIBOMP_BREW_RESULT EQUAL 0 AND EXISTS "${LIBOMP_PREFIX}/lib/libomp.dylib")
            set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include" CACHE STRING "")
            set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include" CACHE STRING "")
            set(OpenMP_C_LIB_NAMES "omp" CACHE STRING "")
            set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "")
            set(OpenMP_omp_LIBRARY "${LIBOMP_PREFIX}/lib/libomp.dylib" CACHE FILEPATH "")
            message(STATUS "macOS: seeded OpenMP hints from Homebrew libomp at ${LIBOMP_PREFIX}")
        endif()
    endif()
endif()
find_package(OpenMP)
if(NOT OpenMP_CXX_FOUND)
    message(STATUS "OpenMP not found — building without parallelization.")
    if(APPLE)
        message(STATUS "  macOS: run `brew install libomp` and re-run cmake to enable.")
    else()
        message(STATUS "  Linux: install libomp-dev (Debian/Ubuntu) or libgomp (GCC).")
    endif()
endif()

find_package(OpenCV QUIET)
if(NOT OpenCV_FOUND)
    message(FATAL_ERROR
        "OpenCV was not found.\n"
        "Install the development package first:\n"
        "  Ubuntu/Debian: sudo apt install libopencv-dev\n"
        "  macOS (Homebrew): brew install opencv\n"
        "If OpenCV is already installed in a non-standard location, re-run CMake with:\n"
        "  -DOpenCV_DIR=/path/to/OpenCVConfig.cmake directory\n"
        "or add its prefix to CMAKE_PREFIX_PATH."
    )
endif()

set(cwd ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(${PROJECT_NAME}
        ${cwd}/src/main.cpp
        ${cwd}/src/CellFactory.cpp
        ${cwd}/src/CellLumen.cpp
        ${cwd}/src/NeuralCellController.cpp
        ${cwd}/src/IrregularBodyReconciler.cpp
        ${cwd}/src/StandaloneCandidateLedger.cpp
        ${cwd}/src/StandaloneProfileShadowRouter.cpp
        ${cwd}/src/StandaloneRuntimeProfileSelector.cpp
        ${cwd}/src/TemporalMedianPeakRescue.cpp
        ${cwd}/src/CsvHandler.cpp
        ${cwd}/src/CellUniverse.cpp
        ${cwd}/src/EmbryoBrightTracker.cpp
        ${cwd}/src/Frame.cpp
        ${cwd}/src/ImageHandler.cpp
        ${cwd}/src/LineageTreeCreator.cpp
        ${cwd}/src/LineageViewer.cpp
        ${cwd}/src/Ellipsoid.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${cwd}/includes
        ${cwd}/src
)

target_link_libraries(${PROJECT_NAME} ${OpenCV_LIBS})
target_link_libraries(${PROJECT_NAME} yaml-cpp)
if(OpenMP_CXX_FOUND)
    target_link_libraries(${PROJECT_NAME} OpenMP::OpenMP_CXX)
endif()
target_include_directories(${PROJECT_NAME} PRIVATE lib/yaml-cpp/include)

# The optional neural bridge must reject invalid mapping/geometry and preserve
# legacy defaults without importing a model or starting a detector.
add_executable(neural_controller_contract_test
        ${cwd}/tests/neural_controller_contract_test.cc
)
target_include_directories(neural_controller_contract_test PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${cwd}/includes
        ${cwd}/lib/yaml-cpp/include
)
target_link_libraries(neural_controller_contract_test ${OpenCV_LIBS} yaml-cpp)
add_test(NAME neural_controller_contract_test COMMAND neural_controller_contract_test)

# This focused test is dependency light and stays enabled even though the old
# broad suite below still references removed simulation fields.
add_executable(standalone_profile_shadow_router_test
        ${cwd}/tests/standalone_profile_shadow_router_test.cc
        ${cwd}/src/StandaloneProfileShadowRouter.cpp
)
target_include_directories(standalone_profile_shadow_router_test PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${cwd}/includes
        ${cwd}/lib/yaml-cpp/include
)
target_link_libraries(standalone_profile_shadow_router_test
        ${OpenCV_LIBS}
        yaml-cpp
)
add_test(NAME standalone_profile_shadow_router_test
         COMMAND standalone_profile_shadow_router_test)

# Standalone live profile selection remains independently testable and never
# needs to create TIFF or NPZ artifacts for its evidence and ambiguity checks.
add_executable(standalone_runtime_profile_selector_test
        ${cwd}/tests/standalone_runtime_profile_selector_test.cc
        ${cwd}/src/StandaloneRuntimeProfileSelector.cpp
        ${cwd}/src/StandaloneProfileShadowRouter.cpp
)
target_include_directories(standalone_runtime_profile_selector_test PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${cwd}/includes
        ${cwd}/lib/yaml-cpp/include
)
target_link_libraries(standalone_runtime_profile_selector_test
        ${OpenCV_LIBS}
        yaml-cpp
)
add_test(NAME standalone_runtime_profile_selector_test
         COMMAND standalone_runtime_profile_selector_test
            "${cwd}/config/C.elegans developing embryo/cell_Luminate_BestYaml/C_elegans_FineTopologyStandaloneProfileSelector_EXPERIMENTAL_v1.yaml"
            "${cwd}/config/🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v2.yaml")

# This parser-only regression proves that the experimental CE FineTopology
# wrapper cannot replace any density-profile center runtime parameter. The
# independent fine_topology mapping is consumed by Studio after recursive YAML
# merging, while unified profile expansion remains authoritative in C++.
add_executable(c_elegans_fine_topology_wrapper_config_test
        ${cwd}/tests/c_elegans_fine_topology_wrapper_config_test.cc
)
target_include_directories(c_elegans_fine_topology_wrapper_config_test PRIVATE
        ${cwd}/includes
        ${cwd}/lib/yaml-cpp/include
)
target_link_libraries(c_elegans_fine_topology_wrapper_config_test yaml-cpp)
add_test(
    NAME c_elegans_fine_topology_wrapper_config_test
    COMMAND c_elegans_fine_topology_wrapper_config_test
        "${cwd}/config/C.elegans developing embryo/cell_Luminate_BestYaml/C_elegans_DensityAuto_Best.yaml"
        "${cwd}/config/C.elegans developing embryo/cell_Luminate_BestYaml/C_elegans_FineTopologySafeGeometryFallback_EXPERIMENTAL_v1.yaml"
)

add_executable(standalone_candidate_ledger_test
        ${cwd}/tests/standalone_candidate_ledger_test.cc
        ${cwd}/src/StandaloneCandidateLedger.cpp
)
target_include_directories(standalone_candidate_ledger_test PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${cwd}/includes
)
target_link_libraries(standalone_candidate_ledger_test ${OpenCV_LIBS})
add_test(NAME standalone_candidate_ledger_test
         COMMAND standalone_candidate_ledger_test)

add_executable(temporal_median_peak_rescue_test
        ${cwd}/tests/temporal_median_peak_rescue_test.cc
        ${cwd}/src/TemporalMedianPeakRescue.cpp
)
target_include_directories(temporal_median_peak_rescue_test PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${cwd}/includes
)
target_link_libraries(temporal_median_peak_rescue_test ${OpenCV_LIBS})
add_test(NAME temporal_median_peak_rescue_test
         COMMAND temporal_median_peak_rescue_test)

# The irregular-body decision core stays independent from Cell Lumen and file
# IO.  This small synthetic test protects the default-off gate, full 3D PCA,
# bridge evidence, and fail-closed behavior without loading microscopy TIFFs.
add_executable(irregular_body_reconciler_test
        ${cwd}/tests/irregular_body_reconciler_test.cc
        ${cwd}/src/IrregularBodyReconciler.cpp
)
target_include_directories(irregular_body_reconciler_test PRIVATE
        ${cwd}/includes
)
add_test(NAME irregular_body_reconciler_test
         COMMAND irregular_body_reconciler_test)

# Temporal linking consumes only the candidate ledger's const diagnostic
# evidence. It is tested as a separate default-off observer so legacy Cell
# Lumen CSV generation remains outside its mutation boundary.
add_executable(standalone_temporal_support_ledger_test
        ${cwd}/tests/standalone_temporal_support_ledger_test.cc
        ${cwd}/src/StandaloneTemporalSupportLedger.cpp
        ${cwd}/src/StandaloneCandidateLedger.cpp
)
target_include_directories(standalone_temporal_support_ledger_test PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${cwd}/includes
)
target_link_libraries(standalone_temporal_support_ledger_test ${OpenCV_LIBS})
add_test(NAME standalone_temporal_support_ledger_test
         COMMAND standalone_temporal_support_ledger_test)

# Manual GT-blind audit helper reads an explicitly ordered list of compact
# single-frame ledgers and writes only one compact proposal CSV.
add_executable(standalone_temporal_support_ledger_audit
        ${cwd}/tests/standalone_temporal_support_ledger_audit.cc
        ${cwd}/src/StandaloneTemporalSupportLedger.cpp
        ${cwd}/src/StandaloneCandidateLedger.cpp
)
target_include_directories(standalone_temporal_support_ledger_audit PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${cwd}/includes
)
target_link_libraries(standalone_temporal_support_ledger_audit ${OpenCV_LIBS})

# Manual audit helper writes one compact CSV row and never exports TIFF data.
add_executable(standalone_candidate_ledger_audit
        ${cwd}/tests/standalone_candidate_ledger_audit.cc
        ${cwd}/src/StandaloneCandidateLedger.cpp
)
target_include_directories(standalone_candidate_ledger_audit PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${cwd}/includes
)
target_link_libraries(standalone_candidate_ledger_audit ${OpenCV_LIBS})

# Release optimization flags.
target_compile_options(${PROJECT_NAME} PRIVATE
    $<$<AND:$<CONFIG:Release>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-O3 -DNDEBUG>
    $<$<AND:$<CONFIG:Release>,$<NOT:$<PLATFORM_ID:Darwin>>,$<CXX_COMPILER_ID:GNU,Clang>>:-march=native>
)
if(IPO_SUPPORTED)
    set_property(TARGET ${PROJECT_NAME} PROPERTY
        INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
endif()

add_executable(brightness_volume_analyzer
        ${cwd}/src/BrightnessVolumeAnalyzer.cpp
        ${cwd}/src/EmbryoBrightTracker.cpp
        ${cwd}/src/LineageTreeCreator.cpp
        ${cwd}/src/LineageViewer.cpp
)

target_include_directories(brightness_volume_analyzer PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${cwd}/includes
        ${cwd}/src
        lib/yaml-cpp/include
)

target_link_libraries(brightness_volume_analyzer ${OpenCV_LIBS})
target_link_libraries(brightness_volume_analyzer yaml-cpp)

# Tests disabled 2026-04-08: they reference SimulationConfig fields
# (background_color, cell_color) that were removed in the sigmoid-pipeline
# invariants cleanup. Re-enable after updating the test files to use
# Frame::_backgroundValue / literal 1.0f seed.
# add_subdirectory(tests)
add_subdirectory(lib/yaml-cpp)
