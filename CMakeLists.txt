cmake_minimum_required(VERSION 3.18)
project(ptychography_experiments LANGUAGES CXX)

find_package(HDF5 REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)

# AppleClang uses Homebrew's keg-only libomp. Honour a user-supplied prefix.
if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" AND NOT OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
    find_program(BREW_EXECUTABLE brew)
    if(BREW_EXECUTABLE)
        execute_process(COMMAND "${BREW_EXECUTABLE}" --prefix libomp
            OUTPUT_VARIABLE OpenMP_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    endif()
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)

find_package(nlohmann_json CONFIG REQUIRED)
find_path(FFTW_INCLUDE_DIR fftw3.h REQUIRED)
find_library(FFTW_LIBRARY fftw3 REQUIRED)
find_library(FFTW_THREADS_LIBRARY fftw3_threads REQUIRED)

add_library(epie_common OBJECT
    reconstruction/run_epie.cpp
    reconstruction/hdf5_io.cpp
    reconstruction/checkpoint.cpp
    reconstruction/batch.cpp
    reconstruction/catalog.cpp
    reconstruction/ptychography_metrics.cpp
    reconstruction/acquisition_768.cpp)
target_compile_features(epie_common PUBLIC cxx_std_20)
target_include_directories(epie_common PUBLIC reconstruction ${FFTW_INCLUDE_DIR})
target_link_libraries(epie_common PUBLIC nlohmann_json::nlohmann_json HDF5::HDF5 ${FFTW_THREADS_LIBRARY} ${FFTW_LIBRARY} Threads::Threads)

# New run descriptors record the source revision of the executable, when available.
execute_process(COMMAND git rev-parse --verify HEAD WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE GIT_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
target_compile_definitions(epie_common PUBLIC PTYCHO_GIT_REVISION="${GIT_REVISION}")

add_executable(run_epie reconstruction/epie.cpp)
add_executable(run_exact_epie reconstruction/exact_epie.cpp)
target_link_libraries(run_epie PRIVATE epie_common OpenMP::OpenMP_CXX)
target_link_libraries(run_exact_epie PRIVATE epie_common)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_fixed_epie tests/test_fixed_epie.cpp reconstruction/epie.cpp)
    target_include_directories(test_fixed_epie PRIVATE reconstruction ${FFTW_INCLUDE_DIR})
    target_compile_features(test_fixed_epie PRIVATE cxx_std_20)
    target_link_libraries(test_fixed_epie PRIVATE OpenMP::OpenMP_CXX ${FFTW_THREADS_LIBRARY} ${FFTW_LIBRARY} Threads::Threads)
    add_test(NAME fixed_epie COMMAND test_fixed_epie)
    set_tests_properties(fixed_epie PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4;OMP_WAIT_POLICY=PASSIVE")

    add_executable(test_amplitude_search tests/test_amplitude_search.cpp)
    target_include_directories(test_amplitude_search PRIVATE reconstruction)
    target_compile_features(test_amplitude_search PRIVATE cxx_std_20)
    add_test(NAME amplitude_search COMMAND test_amplitude_search)
endif()
