cmake_minimum_required(VERSION 3.20)
project(vkshare VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(GNUInstallDirs)

option(VKSHARE_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(VKSHARE_SANITIZE)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "VKSHARE_SANITIZE requires GCC or Clang")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

# Locate the Vulkan loader on common Linux layouts (Debian/Ubuntu multiarch,
# Fedora/Arch/SteamOS, conda-forge) even when only libvulkan.so.1 is installed.
set(VKSHARE_LIB_HINTS
    "$ENV{CONDA_PREFIX}/lib"
    /usr/local/lib /usr/lib /usr/lib64
    /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu
)
if(CMAKE_LIBRARY_ARCHITECTURE)
    list(APPEND VKSHARE_LIB_HINTS "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
endif()
if(NOT Vulkan_LIBRARY)
    find_library(Vulkan_LIBRARY
        NAMES vulkan vulkan-1
        HINTS ${VKSHARE_LIB_HINTS}
    )
    if(NOT Vulkan_LIBRARY)
        find_file(Vulkan_LIBRARY
            NAMES libvulkan.so.1 libvulkan.so
            HINTS ${VKSHARE_LIB_HINTS}
        )
    endif()
endif()
find_package(Vulkan REQUIRED)

add_library(vkshare SHARED src/vkshare.c)
target_include_directories(vkshare
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(vkshare PUBLIC Vulkan::Vulkan)
target_compile_definitions(vkshare PRIVATE VKSHARE_BUILDING)
set_target_properties(vkshare PROPERTIES
    C_VISIBILITY_PRESET hidden
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(vkshare PRIVATE -Wall -Wextra)
endif()

install(TARGETS vkshare
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(FILES include/vkshare.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

option(VKSHARE_BUILD_TESTS "Build vkshare tests" ON)
if(VKSHARE_BUILD_TESTS)
    enable_testing()
    file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/tests/lsan.supp DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/tests)
    add_executable(vkshare_test tests/test_vkshare.c)
    target_link_libraries(vkshare_test PRIVATE vkshare Vulkan::Vulkan)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(vkshare_test PRIVATE -Wall -Wextra)
        # Conda cross-toolchains link executables against an older glibc sysroot
        # while libvulkan.so.1 is the host loader; resolve loader symbols at runtime.
        if(UNIX AND NOT APPLE)
            target_link_options(vkshare_test PRIVATE "-Wl,--allow-shlib-undefined")
        endif()
    endif()
    add_test(NAME vkshare_test COMMAND vkshare_test)
    add_test(NAME vkshare_ipc_test COMMAND vkshare_test --ipc)
    add_test(NAME vkshare_buffer_ipc_test COMMAND vkshare_test --ipc-buffer)
    add_test(NAME vkshare_timeline_test COMMAND vkshare_test --timeline)

    option(VKSHARE_BUILD_GBM_DEMO "Build the optional GBM DMA-BUF import demo" ON)
    if(VKSHARE_BUILD_GBM_DEMO)
        find_library(VKSHARE_GBM_LIBRARY
            NAMES gbm libgbm.so.1
            HINTS ${VKSHARE_LIB_HINTS}
        )
        if(VKSHARE_GBM_LIBRARY)
            add_executable(vkshare_gbm_demo examples/vkshare_gbm_demo.c)
            target_link_libraries(vkshare_gbm_demo PRIVATE vkshare Vulkan::Vulkan ${VKSHARE_GBM_LIBRARY})
            if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(vkshare_gbm_demo PRIVATE -Wall -Wextra)
                if(UNIX AND NOT APPLE)
                    target_link_options(vkshare_gbm_demo PRIVATE "-Wl,--allow-shlib-undefined")
                endif()
            endif()
            add_test(NAME vkshare_gbm_demo COMMAND vkshare_gbm_demo)

            option(VKSHARE_BUILD_WAYLAND_DEMO "Build the optional Wayland + GBM presentation demo" ON)
            if(VKSHARE_BUILD_WAYLAND_DEMO)
                find_path(VKSHARE_WAYLAND_CLIENT_INCLUDE_DIR
                    NAMES wayland-client.h
                    HINTS "$ENV{CONDA_PREFIX}/include" ${VKSHARE_LIB_HINTS}
                    PATH_SUFFIXES include
                )
                find_library(VKSHARE_WAYLAND_CLIENT_LIBRARY
                    NAMES wayland-client
                    HINTS ${VKSHARE_LIB_HINTS}
                )
                if(VKSHARE_WAYLAND_CLIENT_INCLUDE_DIR AND VKSHARE_WAYLAND_CLIENT_LIBRARY)
                    add_executable(vkshare_wayland_demo
                        examples/vkshare_wayland_demo.c
                        examples/wayland_protocols/xdg-shell-protocol.c
                        examples/wayland_protocols/linux-dmabuf-unstable-v1-protocol.c
                    )
                    target_include_directories(vkshare_wayland_demo PRIVATE
                        ${VKSHARE_WAYLAND_CLIENT_INCLUDE_DIR}
                        ${CMAKE_CURRENT_SOURCE_DIR}/examples
                    )
                    target_link_libraries(vkshare_wayland_demo PRIVATE
                        vkshare Vulkan::Vulkan ${VKSHARE_GBM_LIBRARY} ${VKSHARE_WAYLAND_CLIENT_LIBRARY}
                    )
                    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
                        target_compile_options(vkshare_wayland_demo PRIVATE -Wall -Wextra)
                        if(UNIX AND NOT APPLE)
                            target_link_options(vkshare_wayland_demo PRIVATE "-Wl,--allow-shlib-undefined")
                        endif()
                    endif()
                    add_test(NAME vkshare_wayland_demo COMMAND vkshare_wayland_demo)
                    set_tests_properties(vkshare_wayland_demo PROPERTIES ENVIRONMENT "VKSHARE_WAYLAND_MS=300")
                endif()
            endif()
        endif()
    endif()

    option(VKSHARE_BUILD_CUDA_DEMO "Build the optional CUDA Driver API zero-copy interop demo" ON)
    if(VKSHARE_BUILD_CUDA_DEMO)
        find_path(VKSHARE_CUDA_INCLUDE_DIR
            NAMES cuda.h
            HINTS /usr/local/cuda/include /usr/include
        )
        find_library(VKSHARE_CUDA_DRIVER_LIBRARY
            NAMES cuda libcuda.so.1
            HINTS /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib /usr/local/cuda/lib64/stubs
        )
        if(VKSHARE_CUDA_INCLUDE_DIR AND VKSHARE_CUDA_DRIVER_LIBRARY)
            add_executable(vkshare_cuda_demo examples/vkshare_cuda_demo.c)
            target_include_directories(vkshare_cuda_demo PRIVATE ${VKSHARE_CUDA_INCLUDE_DIR})
            target_link_libraries(vkshare_cuda_demo PRIVATE vkshare Vulkan::Vulkan ${VKSHARE_CUDA_DRIVER_LIBRARY})
            if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(vkshare_cuda_demo PRIVATE -Wall -Wextra)
                if(UNIX AND NOT APPLE)
                    target_link_options(vkshare_cuda_demo PRIVATE "-Wl,--allow-shlib-undefined")
                endif()
            endif()
            add_test(NAME vkshare_cuda_demo COMMAND vkshare_cuda_demo)
        endif()
    endif()
endif()
