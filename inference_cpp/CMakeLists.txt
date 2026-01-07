cmake_minimum_required(VERSION 3.10)
project(FireDetector)

set(CMAKE_PREFIX_PATH "/opt/homebrew")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)


find_package(OpenCV REQUIRED)


include_directories(${OpenCV_INCLUDE_DIRS})

# Create the executable named "FireDetector"
add_executable(FireDetector main.cpp)

# Link OpenCV libraries to our executable
target_link_libraries(FireDetector ${OpenCV_LIBS})