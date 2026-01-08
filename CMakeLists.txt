cmake_minimum_required(VERSION 3.10)
project(ParallelPipeline)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)
find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(serial serial/main.cpp)
target_link_libraries(serial ${OpenCV_LIBS})

add_executable(openmp openmp/main.cpp)
target_link_libraries(openmp ${OpenCV_LIBS} OpenMP::OpenMP_CXX)

add_executable(mpi mpi/main.cpp)
target_link_libraries(mpi ${OpenCV_LIBS} MPI::MPI_CXX)
