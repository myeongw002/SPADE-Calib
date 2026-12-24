cmake_minimum_required(VERSION 3.10)
project(hba_standalone LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Prefer /usr/local/lib/cmake/GTSAM (GTSAM 4.3.0) if not explicitly overridden
if(NOT DEFINED GTSAM_DIR AND EXISTS "/usr/local/lib/cmake/GTSAM/GTSAMConfig.cmake")
  set(GTSAM_DIR "/usr/local/lib/cmake/GTSAM" CACHE PATH "GTSAM CMake config dir")
endif()

find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io)
find_package(GTSAM REQUIRED)

get_filename_component(HBA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

add_executable(hba_cli hba_cli.cpp)
target_include_directories(hba_cli PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${HBA_ROOT}/include"
  ${EIGEN3_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
  ${GTSAM_INCLUDE_DIR}
)
target_compile_options(hba_cli PRIVATE -O3 -pthread -fexceptions)
target_compile_definitions(hba_cli PRIVATE ${PCL_DEFINITIONS})
target_link_libraries(hba_cli PRIVATE
  ${PCL_LIBRARIES}
  gtsam
  Threads::Threads
)
set_target_properties(hba_cli PROPERTIES
  BUILD_RPATH "/usr/local/lib"
  INSTALL_RPATH "/usr/local/lib"
)
