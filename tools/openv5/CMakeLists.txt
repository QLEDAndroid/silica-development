cmake_minimum_required(VERSION 3.20)
project(OpenV5 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

option(OPENV5_NATIVE "Build with -march=native (not portable)" OFF)

find_package(Threads REQUIRED)

set(OPENV5_SOURCES
    src/ddb.cpp
    src/ddi.cpp
    src/dvqm.cpp
    src/english.cpp
    src/epr.cpp
    src/fft.cpp
    src/g2p.cpp
    src/json.cpp
    src/mapped_file.cpp
    src/parallel.cpp
    src/phonemizer.cpp
    src/pitch_planner.cpp
    src/render.cpp
    src/schedule.cpp
    src/schedule_notes.cpp
    src/score.cpp
    src/synthesizer.cpp
    src/voicebank.cpp
    src/vqm.cpp
)

add_library(openv5 STATIC ${OPENV5_SOURCES})
target_include_directories(openv5 PUBLIC include)
target_link_libraries(openv5 PUBLIC Threads::Threads)
target_compile_options(openv5 PUBLIC -Wall -Wextra -ffp-contract=off)
if(OPENV5_NATIVE)
    target_compile_options(openv5 PUBLIC -march=native)
endif()

add_executable(openv5_render tools/openv5_render.cpp)
target_link_libraries(openv5_render PRIVATE openv5)
target_compile_definitions(openv5_render PRIVATE OPENV5_NATIVE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/native")

enable_testing()
add_subdirectory(tests)
