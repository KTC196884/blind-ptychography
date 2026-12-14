cmake_minimum_required(VERSION 3.18)
project(ptychography_experiments LANGUAGES CXX)

find_package(HDF5 REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_path(FFTW_INCLUDE_DIR fftw3.h REQUIRED)
find_library(FFTW_LIBRARY fftw3 REQUIRED)
find_library(FFTW_THREADS_LIBRARY fftw3_threads REQUIRED)

add_executable(run_epie
    reconstruction/run_epie.cpp
    reconstruction/epie.cpp
    reconstruction/hdf5_io.cpp
    reconstruction/checkpoint.cpp
    reconstruction/batch.cpp
    reconstruction/catalog.cpp
    reconstruction/ptychography_metrics.cpp
    experiments/acquisition_768.cpp)
target_compile_features(run_epie PRIVATE cxx_std_20)
target_include_directories(run_epie PRIVATE reconstruction ${FFTW_INCLUDE_DIR})
target_link_libraries(run_epie PRIVATE nlohmann_json::nlohmann_json HDF5::HDF5 ${FFTW_THREADS_LIBRARY} ${FFTW_LIBRARY} Threads::Threads)

# New run descriptors record the source revision of the executable, when available.
execute_process(COMMAND git rev-parse --verify HEAD WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE GIT_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
target_compile_definitions(run_epie PRIVATE PTYCHO_GIT_REVISION="${GIT_REVISION}")
