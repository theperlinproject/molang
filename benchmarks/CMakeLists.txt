set(MOLANG_ORIGINAL_DIR "" CACHE PATH "Optional checkout of the previous molang revision to compare against")
add_executable(molang-bench bench.cpp)
target_link_libraries(molang-bench PRIVATE molang::molang)
if(MOLANG_ORIGINAL_DIR)
    file(GLOB _original_sources "${MOLANG_ORIGINAL_DIR}/src/*.cpp")
    add_library(molang_original STATIC ${_original_sources} original.cpp)
    target_include_directories(molang_original PRIVATE "${MOLANG_ORIGINAL_DIR}/include" "${MOLANG_ORIGINAL_DIR}/src")
    # Rename the old namespace so both engines link into one binary.
    target_compile_definitions(molang_original PRIVATE molang=molang_original)
    target_compile_features(molang_original PRIVATE cxx_std_23)
    target_link_libraries(molang-bench PRIVATE molang_original)
    target_compile_definitions(molang-bench PRIVATE MOLANG_BENCH_ORIGINAL=1)
endif()

add_executable(molang-frames frames.cpp)
target_link_libraries(molang-frames PRIVATE molang::molang)

add_executable(molang-particles particles.cpp)
target_link_libraries(molang-particles PRIVATE molang::molang)

add_executable(molang-native native.cpp)
target_link_libraries(molang-native PRIVATE molang::molang)
