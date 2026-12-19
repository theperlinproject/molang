cmake_minimum_required(VERSION 3.20)
project(molang VERSION 0.1.0 LANGUAGES CXX)

option(MOLANG_BUILD_TESTS "Build regression, differential and fuzz tests" ${PROJECT_IS_TOP_LEVEL})
option(MOLANG_BUILD_BENCHMARKS "Build the benchmark suite" ${PROJECT_IS_TOP_LEVEL})
option(MOLANG_BUILD_SHARED "Build molang as a shared library" ${BUILD_SHARED_LIBS})
option(MOLANG_INSTALL "Generate install and package targets" ${PROJECT_IS_TOP_LEVEL})
option(MOLANG_ENABLE_OPENCL "Compile the run-time OpenCL loader where supported" ON)
set(MOLANG_SANITIZE "" CACHE STRING "Sanitizers for tests: address;undefined, thread or memory")

set(MOLANG_SOURCES
    src/Batch.cpp
    src/Compiler.cpp
    src/Cpu.cpp
    src/Expr.cpp
    src/Gpu.cpp
    src/Interpreter.cpp
    src/Jit.cpp
    src/Parser.cpp
    src/Queries.cpp
    src/Runtime.cpp
    src/Vm.cpp
    src/simd/Scalar.cpp)

set(_molang_x86 OFF)
set(_molang_x64 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|i[3-6]86|x86)$" AND NOT EMSCRIPTEN
   AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
    set(_molang_x86 ON)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_molang_x64 ON)
    endif()
endif()
if(CMAKE_GENERATOR_PLATFORM MATCHES "^(ARM|ARM64)$" OR CMAKE_CXX_COMPILER_TARGET MATCHES "^(aarch64|arm)")
    set(_molang_x86 OFF)
    set(_molang_x64 OFF)
endif()

if(_molang_x86)
    list(APPEND MOLANG_SOURCES src/simd/Sse2.cpp src/simd/Sse41.cpp src/simd/Avx.cpp)
    if(_molang_x64)
        list(APPEND MOLANG_SOURCES src/simd/Avx512.cpp)
    endif()
    # Wider kernels run only after run-time detection. Their translation units
    # include nothing with inline functions or templates (see simd/Kernel.hpp),
    # so code built for a wider instruction set cannot replace baseline code at
    # link time. MSVC compiles the intrinsics without /arch, so it gets no flag
    # at all: /arch:AVX512 there once let AVX-512 code reach CPUs without it.
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        # No per-file instruction-set flags.
    elseif(MSVC)
        set_source_files_properties(src/simd/Sse41.cpp PROPERTIES COMPILE_OPTIONS "-msse4.1")
        set_source_files_properties(src/simd/Avx.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
        set_source_files_properties(src/simd/Avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f")
    else()
        set_source_files_properties(src/simd/Sse2.cpp PROPERTIES COMPILE_OPTIONS "-msse2")
        set_source_files_properties(src/simd/Sse41.cpp PROPERTIES COMPILE_OPTIONS "-msse4.1")
        set_source_files_properties(src/simd/Avx.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
        set_source_files_properties(src/simd/Avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f")
    endif()
endif()
list(APPEND MOLANG_SOURCES src/simd/Neon.cpp src/simd/Wasm.cpp)

if(MOLANG_BUILD_SHARED)
    add_library(molang SHARED ${MOLANG_SOURCES})
    target_compile_definitions(molang PUBLIC MOLANG_SHARED PRIVATE MOLANG_BUILDING)
    set_target_properties(molang PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
                                            VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
else()
    add_library(molang STATIC ${MOLANG_SOURCES})
endif()
add_library(molang::molang ALIAS molang)
target_compile_features(molang PUBLIC cxx_std_23)
target_include_directories(molang PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                         $<INSTALL_INTERFACE:include>)
set_target_properties(molang PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_EXTENSIONS OFF)
# Every backend must produce identical results, so the compiler may not fuse
# multiplies and adds behind our back.
if(MSVC)
    target_compile_options(molang PRIVATE /fp:precise)
    target_compile_definitions(molang PRIVATE _CRT_SECURE_NO_WARNINGS)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(molang PRIVATE /clang:-ffp-contract=off)
    endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(molang PRIVATE -ffp-contract=off)
endif()
if(MOLANG_ENABLE_OPENCL AND NOT EMSCRIPTEN AND NOT IOS AND NOT CMAKE_SYSTEM_NAME STREQUAL "WindowsStore")
    target_link_libraries(molang PRIVATE ${CMAKE_DL_LIBS})
else()
    target_compile_definitions(molang PRIVATE MOLANG_NO_OPENCL=1)
endif()
find_package(Threads)
if(Threads_FOUND)
    target_link_libraries(molang PUBLIC Threads::Threads)
endif()

if(MOLANG_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    install(TARGETS molang EXPORT molangTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(DIRECTORY include/molang DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT molangTargets NAMESPACE molang:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/molang)
    configure_package_config_file(cmake/molangConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/molangConfig.cmake
                                  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/molang)
    write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/molangConfigVersion.cmake
                                     COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/molangConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/molangConfigVersion.cmake
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/molang)
    install(FILES LICENSE README.md DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/molang)
    set(CPACK_PACKAGE_NAME molang)
    set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
    set(CPACK_GENERATOR ZIP TGZ)
    set(CPACK_RESOURCE_FILE_LICENSE ${CMAKE_CURRENT_SOURCE_DIR}/LICENSE)
    include(CPack)
endif()

if(MOLANG_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
if(MOLANG_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
