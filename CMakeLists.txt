cmake_minimum_required(VERSION 3.18)
project(ptychography_experiments LANGUAGES CXX)

find_package(HDF5 REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)
find_path(FFTW_INCLUDE_DIR fftw3.h REQUIRED)
find_library(FFTW_LIBRARY fftw3 REQUIRED)
find_library(FFTW_THREADS_LIBRARY fftw3_threads REQUIRED)

add_library(ptychography_hdf5 reconstruction/hdf5_io.cpp)
target_compile_features(ptychography_hdf5 PUBLIC cxx_std_20)
target_include_directories(ptychography_hdf5 PUBLIC reconstruction ${FFTW_INCLUDE_DIR})
target_link_libraries(ptychography_hdf5 PUBLIC HDF5::HDF5 ${FFTW_THREADS_LIBRARY} ${FFTW_LIBRARY} Threads::Threads)

add_executable(run_epie reconstruction/run_epie.cpp analysis/ptychography_metrics.cpp)
target_link_libraries(run_epie PRIVATE ptychography_hdf5)
