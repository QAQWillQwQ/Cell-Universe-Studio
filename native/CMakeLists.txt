cmake_minimum_required(VERSION 3.20)

project(cell_genesis_cell_lumen_backend LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CELLUNIVERSE_CPP_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../C++" CACHE PATH "Read only CellUniverse C++ source tree")

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(OpenMP QUIET)

add_subdirectory(
    "${CELLUNIVERSE_CPP_ROOT}/lib/yaml-cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/yaml-cpp"
    EXCLUDE_FROM_ALL
)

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
    "${CELLUNIVERSE_CPP_ROOT}/src/Ellipsoid.cpp"
)

target_include_directories(celluniverse PRIVATE
    "${CELLUNIVERSE_CPP_ROOT}/includes"
    "${CELLUNIVERSE_CPP_ROOT}/src"
    "${CELLUNIVERSE_CPP_ROOT}/lib/yaml-cpp/include"
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(celluniverse PRIVATE ${OpenCV_LIBS} yaml-cpp)
if(OpenMP_CXX_FOUND)
    target_link_libraries(celluniverse PRIVATE OpenMP::OpenMP_CXX)
endif()

target_compile_options(celluniverse PRIVATE
    $<$<AND:$<CONFIG:Release>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-O3 -DNDEBUG>
)

if(APPLE)
    target_link_options(celluniverse PRIVATE -Wl,-dead_strip_dylibs)
endif()
